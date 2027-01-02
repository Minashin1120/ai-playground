const COST_BREAKDOWN_KEYS=[{key:"input",label:"\u5165\u529B"},{key:"output",label:"\u51FA\u529B"},{key:"\
cache_read",label:"\u30AD\u30E3\u30C3\u30B7\u30E5\u8AAD\u8FBC"},{key:"cache_write",label:"\u30AD\u30E3\u30C3\u30B7\u30E5\u66F8\u8FBC"},
{key:"cache_storage",label:"\u30AD\u30E3\u30C3\u30B7\u30E5\u4FDD\u5B58"},{key:"tools",label:"\u30C4\u30FC\u30EB\u30FB\u691C\u7D22"},
{key:"other",label:"\u305D\u306E\u4ED6"}];function emptyCostBreakdown(){const e={};for(const{key:t}of COST_BREAKDOWN_KEYS)
e[t]={low:0,high:0};return e}l(emptyCostBreakdown,"emptyCostBreakdown");function addBreakdownPart(e,t,n,i=n){
!e||!e[t]||(e[t].low+=Number(n)||0,e[t].high+=Number(i)||0)}l(addBreakdownPart,"addBreakdownPart");function mergeCostBreakdown(e,t){
if(!(!e||!t))for(const{key:n}of COST_BREAKDOWN_KEYS)t[n]&&addBreakdownPart(e,n,t[n].low,t[n].high)}l(
mergeCostBreakdown,"mergeCostBreakdown");function diffCostBreakdown(e,t){var i,a,o,r;const n=emptyCostBreakdown();
for(const{key:c}of COST_BREAKDOWN_KEYS)n[c].low=Math.max(0,(((i=e==null?void 0:e[c])==null?void 0:i.
low)||0)-(((a=t==null?void 0:t[c])==null?void 0:a.low)||0)),n[c].high=Math.max(0,(((o=e==null?void 0:
e[c])==null?void 0:o.high)||0)-(((r=t==null?void 0:t[c])==null?void 0:r.high)||0));return n}l(diffCostBreakdown,
"diffCostBreakdown");function estimateConversationCost(e,t=costPricing,n=e){var c,d,u,m,g;const i={low:0,
high:0,priced:0,unpriced:0,inferred:0,long:0,requests:0,items:[],breakdown:emptyCostBreakdown(),cache_saving:emptyCacheSaving()},
a=l((b,y,v,k,_,C=!1)=>{const L={low:i.low,high:i.high,priced:i.priced,unpriced:i.unpriced,long:i.long,
breakdown:JSON.parse(JSON.stringify(i.breakdown)),cache_saving:{...i.cache_saving}};addRequestCost(i,
b,t,y,k,_,C),i.items.push(describeRequestCost(i,L,b,y,t,!!k,!!_,!!v))},"capture"),o=new Map((n||[]).
filter(Boolean).map(b=>[String(b.id),b])),r=new Set;for(const b of e||[]){if(!b||b.role!=="assistant"||
r.has(String(b.id)))continue;r.add(String(b.id));let y=null;try{y=typeof b.thought_data=="string"?JSON.
parse(b.thought_data):b.thought_data}catch{}!y&&Array.isArray(b.pricing_calls)&&(y={pricing_calls:b.
pricing_calls});const v=((c=/^\d{4}-\d{2}-\d{2}/.exec(b.created_at||""))==null?void 0:c[0])||(t==null?
void 0:t.checked_at),k=((d=b.batch_job)==null?void 0:d.state)==="JOB_STATE_SUCCEEDED"||b.batch===!0,
_=(o.get(String(b.parent_id))||b).prompt_options||b.prompt_options||{},C=_&&_.gemini_flex===!0||b.flex===
!0,L=_&&_.gemini_free_tier===!0||b.gemini_free_tier===!0;if(Array.isArray(y==null?void 0:y.pricing_calls)){
y.pricing_calls.length||i.priced++;for(const A of y.pricing_calls){if(!A||typeof A!="object"){i.unpriced++;
continue}const O=((u=/^\d{4}-\d{2}-\d{2}/.exec(A.created_at||""))==null?void 0:u[0])||v,D=costRate(t,
A.model,O);let H=(D==null?void 0:D.image_selector)==="speed"&&!A.speed&&A.model===b.model?{...A,speed:legacyImageRequest(
b,o).speed}:A;!H.created_at&&b.created_at&&(H={...H,created_at:b.created_at}),a(H,O,!1,k,C,L)}continue}
const F=costRate(t,b.model,v);if((F==null?void 0:F.unit)==="image"){a(legacyImageRequest(b,o),v,!1,!1,
C,L);continue}if(F!=null&&F.unit&&F.unit!=="token"){a(legacyUnitRequest(b,o,F),v,!0,!1,C,L);continue}
const B=costTokenNumber(b.tokens_out);if(B===null&&!b.content&&!b.tokens)continue;if(B===null){i.unpriced++;
continue}let N=(m=costTokenNumber(y==null?void 0:y.pricing_input_tokens))!=null?m:costTokenNumber(b.
tokens_in),P=!1,I=!1;if(N===null){i.inferred++,I=!0,N=0;let A=b.parent_id;const O=new Set([String(b.
id)]);for(A==null&&(P=!0);A!=null;){const D=String(A);if(O.has(D)||!o.has(D)){P=!0;break}O.add(D);const H=o.
get(D),R=H.role==="user"?costTokenNumber(H.tokens_in):(g=costTokenNumber(H.tokens_content))!=null?g:
costTokenNumber(H.tokens_out)===null?null:Math.max(0,Number(H.tokens_out)-(costTokenNumber(H.tokens_thought)||
0));R===null?P=!0:N+=R,A=H.parent_id}}const T={model:b.model,input_tokens:N,output_tokens:B,complete:!P,
...b.created_at?{created_at:b.created_at}:{}};if(F!=null&&F.image_per_image){let A=b.image_url;try{typeof A==
"string"&&(A=JSON.parse(A))}catch{A=A?[A]:[]}const O=Array.isArray(A)&&A.length?A.length:/!\[Image\]\(/i.
test(String(b.content||""))?1:0;O&&(T.images=O)}a(T,v,I,k,C,L)}return i}l(estimateConversationCost,"\
estimateConversationCost");function costMoneyText(e){const t=Number(e||0);return t>0&&t<1e-6?"<$0.00\
0001":`$${t.toFixed(6)}`}l(costMoneyText,"costMoneyText");function costAmountText(e){return!e||!e.priced?
"\u7B97\u51FA\u4E0D\u53EF":e.lowerBound?`${costMoneyText(e.low)}\u4EE5\u4E0A`:e.high-e.low>1e-12?`${costMoneyText(
e.low)}\u301C${costMoneyText(e.high)}`:costMoneyText(e.low)}l(costAmountText,"costAmountText");function describeRequestCost(e,t,n,i,a,o,r,c){
const d=l(v=>costTokenNumber(v),"count");let u=d(n.cache_write_tokens)||0;for(const v of["5m","1h","\
30m","12h"])u=Math.max(u,d(n[`cache_write_${v}_tokens`])||0);const m=["5m","1h","30m","12h"].reduce(
(v,k)=>v+(d(n[`cache_write_${k}_tokens`])||0),0),g=["web_search_calls","file_search_calls","groundin\
g_queries","code_execution_calls"].reduce((v,k)=>v+(d(n[k])||0),0),b=e.priced>t.priced,y=b?e.unpriced>
t.unpriced?"\u4E00\u90E8\u672A\u7B97\u5165":"":costRate(a,n.model,i)?"\u4F7F\u7528\u91CF\u672A\u53D6\u5F97":
"\u5358\u4FA1\u672A\u767B\u9332";return{model:String(n.model||""),date:i,input:d(n.input_tokens),output:d(
n.output_tokens),cache_read:d(n.cache_read_tokens),cache_write:Math.max(u,m)||null,images:d(n.images),
pages:d(n.pages),characters:d(n.characters),songs:d(n.songs),duration_ms:d(n.duration_ms),tools:g,low:e.
low-t.low,high:e.high-t.high,breakdown:diffCostBreakdown(e.breakdown,t.breakdown),cache_saving:diffCacheSaving(
e.cache_saving,t.cache_saving),priced:b,reason:y,inferred:!!c,long:e.long>t.long,batch:!!o,flex:!!r,
api_key_id:String(n.api_key_id||""),api_key_label:String(n.api_key_label||""),api_key_inferred:!!n.api_key_inferred}}
l(describeRequestCost,"describeRequestCost");function costItemTokenText(e){var n,i;const t=[];return e.
images!==null&&e.images!==void 0&&t.push(`${e.images}\u679A`),e.songs!==null&&e.songs!==void 0&&t.push(
`${e.songs}\u66F2`),e.pages!==null&&e.pages!==void 0&&t.push(`${e.pages}\u30DA\u30FC\u30B8`),e.characters!==
null&&e.characters!==void 0&&t.push(`${e.characters}\u6587\u5B57`),e.duration_ms!==null&&e.duration_ms!==
void 0&&t.push(`${(e.duration_ms/1e3).toFixed(1)}\u79D2`),(e.input!==null||e.output!==null)&&t.push(
`\u5165 ${(n=e.input)!=null?n:"-"} / \u51FA ${(i=e.output)!=null?i:"-"}`),(e.cache_read||e.cache_write)&&
t.push(`\u30AD\u30E3\u30C3\u30B7\u30E5 \u8AAD\u8FBC ${e.cache_read||0} / \u66F8\u8FBC ${e.cache_write||
0}`),e.tools&&t.push(`\u30C4\u30FC\u30EB ${e.tools}\u56DE`),t.join(" \xB7 ")}l(costItemTokenText,"co\
stItemTokenText");function costItemJpyText(e,t){if(!t||!e.priced)return"";const n=jpyMoneyText(e.low*
t.rate);return e.high-e.low>1e-12?`\u7D04${n}\u301C${jpyMoneyText(e.high*t.rate)}`:`\u7D04${n}`}l(costItemJpyText,
"costItemJpyText");function appendCostItemList(e,t){const n=document.createElement("div");n.className=
"text-[11px]",n.style.cssText="max-height:16rem;overflow-y:auto;margin-top:0.5rem;",t.forEach((i,a)=>{
const o=document.createElement("div");o.style.cssText="border-top:1px solid rgba(107,114,128,0.4);pa\
dding:0.25rem 0;";const r=document.createElement("div");r.className="flex justify-between";const c=document.
createElement("span");c.className="font-mono",c.textContent=`${a+1}. ${i.model||"\u30E2\u30C7\u30EB\u4E0D\u660E"}`;
const d=document.createElement("span");d.className="font-mono",d.textContent=costAmountText(i),r.append(
c,d),o.appendChild(r);const u=document.createElement("div");u.className="text-gray-400";const m=[];i.
inferred&&m.push("\u5C65\u6B74\u304B\u3089\u63A8\u5B9A"),i.long&&m.push("\u9577\u6587\u6599\u91D1"),
i.batch&&m.push("Batch"),i.flex&&m.push("Flex"),i.reason&&m.push(i.reason);const g=costItemJpyText(i,
costJpyRate),b=costBreakdownInlineText(i.breakdown),y=costItemCacheSavingText(i),v=[costItemTokenText(
i),b,y,i.date,m.join(" / "),g].filter(Boolean);v.length&&(u.textContent=v.join(" \xB7 ")),v.length&&
o.appendChild(u),n.appendChild(o)}),e.appendChild(n)}l(appendCostItemList,"appendCostItemList");function costEstimateLabel(e,t="\
\u8CBB\u7528\u4E88\u60F3"){return!e||!e.priced?`${t}: \u7B97\u51FA\u4E0D\u53EF`:`${t}: ${costAmountText(
e)}${e.unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":""}`}l(costEstimateLabel,"costEstimateL\
abel");const COST_JPY_RATE_STORAGE_KEY="cost_jpy_rate_v1",COST_JPY_RATE_TTL_MS=720*60*1e3,COST_JPY_RATE_NOTE="\
\u7121\u6599\u306E\u516C\u958B\u70BA\u66FF\u30EC\u30FC\u30C8\uFF08\u6B27\u5DDE\u4E2D\u592E\u9280\u884C\u306E\u53C2\u8003\u30EC\u30FC\u30C8\u306A\u3069\uFF09\u3067\u30C9\u30EB\u304B\u3089\u5186\u3078\u63DB\u7B97\u3057\u305F\u6982\u7B97\u3067\u3059\u3002\u5B9F\u969B\u306E\u8ACB\u6C42\u6642\u306E\u30EC\u30FC\u30C8\u3068\u306F\u7570\u306A\u308A\u307E\u3059\u3002",
COST_JPY_RATE_SOURCES=[{name:"ECB",url:"https://api.frankfurter.dev/v2/rates?base=USD&quotes=JPY",read:l(
e=>{const t=Array.isArray(e)?e.find(n=>n&&n.quote==="JPY"):null;return{rate:Number(t==null?void 0:t.
rate),date:t==null?void 0:t.date}},"read")},{name:"currency-api",url:"https://cdn.jsdelivr.net/npm/@\
fawazahmed0/currency-api@latest/v1/currencies/usd.json",read:l(e=>{var t;return{rate:Number((t=e==null?
void 0:e.usd)==null?void 0:t.jpy),date:e==null?void 0:e.date}},"read")}];let costJpyRate=null,costJpyRateFailed=!1,
costJpyRateFailedAt=0,costJpyRatePromise=null;function normalizeJpyRate(e){const t=Number(e==null?void 0:
e.rate);return!Number.isFinite(t)||t<50||t>500?null:{rate:t,date:typeof e.date=="string"?e.date.slice(
0,10):"",source:e.source||""}}l(normalizeJpyRate,"normalizeJpyRate");function readCachedJpyRate(){try{
const e=JSON.parse(localStorage.getItem(COST_JPY_RATE_STORAGE_KEY)||"null");return!e||!(Date.now()-Number(
e.saved)<COST_JPY_RATE_TTL_MS)?null:normalizeJpyRate(e)}catch{return null}}l(readCachedJpyRate,"read\
CachedJpyRate");function loadJpyRate(){if(costJpyRate)return Promise.resolve(costJpyRate);if(costJpyRateFailed&&
Date.now()-costJpyRateFailedAt<6e4)return Promise.resolve(null);if(costJpyRatePromise)return costJpyRatePromise;
costJpyRateFailed=!1;const e=readCachedJpyRate();return e?(costJpyRate=e,Promise.resolve(e)):(costJpyRatePromise=
(async()=>{for(const t of COST_JPY_RATE_SOURCES){let n=null;try{const i=new AbortController;n=setTimeout(
()=>i.abort(),6e3);const a=await fetch(t.url,{signal:i.signal,credentials:"omit"});if(!a.ok)continue;
const o=normalizeJpyRate({...t.read(await a.json()),source:t.name});if(!o)continue;costJpyRate=o;try{
localStorage.setItem(COST_JPY_RATE_STORAGE_KEY,JSON.stringify({...o,saved:Date.now()}))}catch{}return o}catch{}finally{
clearTimeout(n)}}return costJpyRateFailed=!0,costJpyRateFailedAt=Date.now(),null})().finally(()=>{costJpyRatePromise=
null}),costJpyRatePromise)}l(loadJpyRate,"loadJpyRate");function jpyMoneyText(e){return e>0?e<.01?"0\
.01\u5186\u672A\u6E80":e<1e3?`${e.toFixed(2)}\u5186`:`${Math.round(e).toLocaleString("ja-JP")}\u5186`:
"0\u5186"}l(jpyMoneyText,"jpyMoneyText");function costEstimateJpyLabel(e,t){if(!e||!e.priced||!t)return"\
\u65E5\u672C\u5186\u63DB\u7B97: \u7B97\u51FA\u4E0D\u53EF";const n=jpyMoneyText(e.low*t.rate),i=e.lowerBound?
n.endsWith("\u672A\u6E80")?n:`${n}\u4EE5\u4E0A`:e.high-e.low>1e-12?`${n}\u301C${jpyMoneyText(e.high*
t.rate)}`:n,a=e.unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":"",o=t.date?`\u30FB${t.date}`:
"";return`\u65E5\u672C\u5186\u63DB\u7B97: \u7D04${i}${a}\uFF08\u53C2\u8003\u30EC\u30FC\u30C8 1\u30C9\u30EB=${t.
rate.toFixed(2)}\u5186${o}\uFF09`}l(costEstimateJpyLabel,"costEstimateJpyLabel");function fillCostEstimateJpy(e,t){
if(e){if(!t||!t.priced){e.textContent=`\u65E5\u672C\u5186\u63DB\u7B97: ${!costPricing&&!costPricingFailed?
"\u63DB\u7B97\u4E2D\u2026":"\u7B97\u51FA\u4E0D\u53EF"}`;return}if(e.title=COST_JPY_RATE_NOTE,e.textContent=
"\u65E5\u672C\u5186\u63DB\u7B97: \u63DB\u7B97\u4E2D\u2026",costJpyRate){e.textContent=costEstimateJpyLabel(
t,costJpyRate);return}loadJpyRate().then(n=>{e.textContent=n?costEstimateJpyLabel(t,n):"\u65E5\u672C\u5186\u63DB\u7B97: \u70BA\u66FF\u30EC\u30FC\u30C8\
\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F"})}}l(fillCostEstimateJpy,"fillCo\
stEstimateJpy");function refreshCostBar(e=costBarPath){costBarReady=!0,costBarPath=e;const t=get("to\
tal-cost-estimate");if(!t)return;const n=e.some(a=>a&&a.role==="assistant"&&(a.content||Number(a.tokens_out)>
0));t.classList.toggle("hidden",!n);const i=estimateConversationCost(e,costPricing,e);t.textContent=
costPricing?costEstimateLabel(i,"\u8CBB\u7528\u4E88\u60F3")+costCacheSavingBadge(i):`\u8CBB\u7528\u4E88\u60F3: ${costPricingFailed?
"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`,t.title=COST_ESTIMATE_NOTE,
messageMeta.__total__&&(messageMeta.__total__.cost_estimate=costPricing?i:null),t.onclick=()=>openTokenDetail(
"__total__"),typeof document!="undefined"&&typeof document.querySelectorAll=="function"&&document.querySelectorAll(
".msg-cost-estimate-btn[data-msg-id]").forEach(a=>{const o=a.dataset.msgId,r=e.find(d=>d&&String(d.id)===
String(o));if(!r)return;const c=costPricing?estimateConversationCost([r],costPricing,e):null;messageMeta[o]&&
(messageMeta[o].cost_estimate=c),a.textContent=costPricing?costEstimateLabel(c,"\u8CBB\u7528\u4E88\u60F3")+
costCacheSavingBadge(c):`\u8CBB\u7528\u4E88\u60F3: ${costPricingFailed?"\u7B97\u51FA\u4E0D\u53EF":"\u6599\
\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`,a.title=COST_ESTIMATE_NOTE})}l(refreshCostBar,"r\
efreshCostBar"),fetch("/static/model_pricing.json?checked=2026-12-26",{credentials:"same-origin"}).then(
e=>{if(!e.ok)throw new Error("pricing_unavailable");return e.json()}).then(e=>{costPricing=e,costBarReady&&
refreshCostBar(),typeof refreshModelModalCachePricing=="function"&&refreshModelModalCachePricing(),usageCostPendingData&&
renderUsageCostSummary(usageCostPendingData)}).catch(()=>{costPricingFailed=!0,costBarReady&&refreshCostBar(),
usageCostPendingData&&setUsageCostStatus("\u8CBB\u7528\u4E88\u60F3: \u7B97\u51FA\u4E0D\u53EF")});function legacyUnitRequest(e,t,n){
const i=t.get(String(e.parent_id));if(n.unit==="song")return{model:e.model,songs:1,complete:!0};if(n.
unit==="page"){const a=/合計処理ページ数:\s*(\d+)/.exec(String(e.content||""));return{model:e.
model,pages:a?Number(a[1]):1,complete:!!a}}if(n.unit==="character"){const a=i!=null&&i.content?String(
i.content).length:null;return{model:e.model,characters:a,complete:a!==null}}if(n.unit==="video"){const a=(i==
null?void 0:i.prompt_options)||{},o=String(e.model||"").startsWith("grok-")?a.grok_video_duration:a.
gemini_video_duration,r=costTokenNumber(o),c=String((String(e.model||"").startsWith("grok-")?a.grok_video_resolution:
a.gemini_video_resolution)||"").toLowerCase();return{model:e.model,duration_ms:r?r*1e3:null,resolution:c||
null,complete:!1}}return{model:e.model,complete:!1}}l(legacyUnitRequest,"legacyUnitRequest");function requestImageUnitCost(e,t,n,i,a){
var k,_,C,L,F,B,N;const o=a?.5:1,r=i&&(k=n.batch_multiplier)!=null?k:1,c=costTokenNumber(t.input_tokens),
d=costTokenNumber(t.output_tokens);if((c!==null||d!==null)&&(n.image_output!=null||n.output!=null)){
const P=requestTokenCost(t,n,!1,i,a);e.low+=P.low,e.high+=P.high,e.breakdown&&P.breakdown&&mergeCostBreakdown(
e.breakdown,P.breakdown),e.cache_saving&&P.cache_saving&&mergeCacheSaving(e.cache_saving,P.cache_saving),
P.lowerBound&&(e.lowerBound=!0),e.priced++,(t.complete===!1||P.incomplete)&&e.unpriced++;return}const u=costTokenNumber(
t.images);if(u===null){e.unpriced++;return}let m=null,g=null,b=!1,y=!1;if(n.per_image_rates){const P=n.
per_image_rates,I=t.quality&&t.quality!=="auto"?P[t.quality]:null,T=t.size&&t.size!=="auto"?t.size:null,
A=[];I?T&&I[T]!=null?A.push(I[T]):Object.values(I).forEach(O=>{typeof O=="number"&&A.push(O)}):Object.
values(P).forEach(O=>Object.entries(O).forEach(([D,H])=>{(!T||D===T)&&typeof H=="number"&&A.push(H)})),
A.length&&(m=u*Math.min(...A)*r*o,g=u*Math.max(...A)*r*o,A.length>1&&(y=!0))}if(m===null&&n.resolution_rates&&
t.resolution&&n.resolution_rates[t.resolution]!=null){const P=n.resolution_rates[t.resolution],I=typeof P==
"number"?P:(C=(_=P[t.quality])!=null?_:P.low)!=null?C:Object.values(P)[0];Number.isFinite(I)&&(m=u*I,
g=u*I)}if(m===null){const P=(B=(L=n.image_rates)==null?void 0:L[t.operation])!=null?B:(F=n.image_rates)==
null?void 0:F.generate,I=P==null?void 0:P[n.image_selector==="speed"?t.speed:t.quality],T=String(t.resolution||
"").toLowerCase(),A=I&&typeof I=="object"&&T&&typeof I[T]=="number"?I[T]:null;if(typeof P=="number"||
typeof I=="number"||typeof A=="number"){const O=typeof P=="number"?P:typeof I=="number"?I:A;m=u*O*o,
g=u*O*o}else{const O=I&&typeof I=="object"?Object.entries(I).filter(([D,H])=>D!=="minimum"&&typeof H==
"number").map(([,D])=>D):[];if(O.length)m=u*Math.min(...O)*o,g=u*Math.max(...O)*o,Math.min(...O)!==Math.
max(...O)&&(y=!0);else{const D=(N=I==null?void 0:I.minimum)!=null?N:P==null?void 0:P.minimum;if(b=Number.
isFinite(D),!Number.isFinite(D)){e.unpriced++;return}m=u*D*o,g=u*D*o}}}const v=(costTokenNumber(t.input_images)||
0)*(n.input_image_rate||0);e.low+=m+v,e.high+=g+v,e.breakdown&&(v>0&&addBreakdownPart(e.breakdown,"i\
nput",v,v),(m>0||g>0)&&addBreakdownPart(e.breakdown,"other",m,g)),e.cache_saving&&addCacheSavingPart(
e.cache_saving,0,0,m+v,g+v,!1),e.priced++,b&&(e.lowerBound=!0),(t.complete===!1||b||y)&&e.unpriced++}
l(requestImageUnitCost,"requestImageUnitCost");function requestUnitCost(e,t,n,i=!1,a=!1){var g,b,y,v;
if(n.unit==="image"){requestImageUnitCost(e,t,n,i,a);return}const o=i&&(g=n.batch_multiplier)!=null?
g:1,r=a?.5:1;let c=0,d=0,u=t.complete===!1,m=!1;if(n.unit==="song")c=d=((b=costTokenNumber(t.songs))!=
null?b:1)*(n.song_rate||0);else if(n.unit==="page"){const k=costTokenNumber(t.pages);if(k===null){e.
unpriced++;return}c=d=k*(n.page_rate||0)*o}else if(n.unit==="character"){const k=costTokenNumber(t.characters);
if(k===null){e.unpriced++;return}c=d=k*(n.character_rate||0)/1e6}else if(n.unit==="duration"){const k=costTokenNumber(
t.duration_ms),_=(costTokenNumber(t.audio_in_ms)||0)+(costTokenNumber(t.audio_out_ms)||0),C=k!==null?
k/6e4:t.audio_in_ms!=null||t.audio_out_ms!=null?_/6e4:null;if(C===null&&n.duration_rate_per_minute>0)
c=n.duration_rate_per_minute/60,d=n.duration_rate_per_minute,u=!0;else{const L=(C||0)*(n.duration_rate_per_minute||
0),F=(costTokenNumber(t.standby_ms)||0)/6e4*(n.standby_rate_per_minute||0),B=(costTokenNumber(t.text_turns)||
0)*(n.text_turn_rate||0);c=d=L+F+B}}else if(n.unit==="video"){const k=costTokenNumber(t.input_tokens),
_=costTokenNumber(t.video_output_tokens);if(n.video_output!=null&&k!==null&&_!==null){const C=costTokenNumber(
t.output_tokens)||_,L=Math.max(0,C-_);c=d=(k*(n.input||0)+L*(n.output||0)+_*n.video_output)/1e6}else{
const C=t.duration_ms!=null?costTokenNumber(t.duration_ms)/1e3:costTokenNumber(t.duration_seconds),L=t.
without_audio&&n.video_only_rates?n.video_only_rates:n.video_rates||{},F=String(t.resolution||"").toLowerCase(),
B=F&&L[F]!=null?L[F]:null,N=Object.values(L).filter(P=>typeof P=="number");if(C!==null){const P=(y=B!=
null?B:L.default)!=null?y:N.length?Math.min(...N):0,I=(v=B!=null?B:L.default)!=null?v:N.length?Math.
max(...N):0,T=(costTokenNumber(t.input_images)||0)*(n.input_image_rate||0);c=C*P+T,d=C*I+T,B==null&&
N.length>1&&(u=!0)}else if(N.length){const P=String(t.model||"").startsWith("grok-")?5:8;c=P*Math.min(
...N),d=P*Math.max(...N),u=!0}else{e.unpriced++;return}}}else{e.unpriced++;return}e.low+=c*r,e.high+=
d*r,e.breakdown&&addBreakdownPart(e.breakdown,"other",c*r,d*r),e.cache_saving&&addCacheSavingPart(e.
cache_saving,0,0,c*r,d*r,!1),e.priced++,m&&(e.lowerBound=!0),u&&e.unpriced++}l(requestUnitCost,"requ\
estUnitCost");function isDefinitelyDeepSeekOffPeak(e,t){if(!t||!Array.isArray(t.peak_utc_windows)||!t.
peak_utc_windows.length)return!1;const n=String((e==null?void 0:e.created_at)||"").trim(),i=/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.
exec(n);if(!i)return!1;const a=new Date(Date.UTC(Number(i[1]),Number(i[2])-1,Number(i[3]),Number(i[4]),
Number(i[5]))),o=a.getUTCDay();if(o===0||o===6)return!0;const r=a.getUTCHours();return!t.peak_utc_windows.
some(c=>Array.isArray(c)&&r>=c[0]&&r<c[1])}l(isDefinitelyDeepSeekOffPeak,"isDefinitelyDeepSeekOffPea\
k");function requestTokenCost(e,t,n,i,a=!1){var mt,It,sn,jt,Ot,Nt,Rt,Ut,an,Jt,Mt,ie,Me,Fe,Ne,bt,vt,Ct,
lt,Tt,ht,et,Gt,pn,Bt,Ft,on,Xt,Yt,xn,Ue,ze,yt,Dt,mn;const o=costTokenNumber(e.input_tokens),r=costTokenNumber(
e.output_tokens);let c=o||0,d=r||0,u=!1;const m=costTokenNumber(e.audio_input_tokens),g=costTokenNumber(
e.text_input_tokens),b=costTokenNumber(e.image_input_tokens),y=costTokenNumber(e.audio_output_tokens),
v=costTokenNumber(e.image_output_tokens);let k=null,_=null;t.audio_tokens_per_second&&(o===null&&(e.
audio_in_ms!=null||e.duration_ms!=null)&&(k=(costTokenNumber((mt=e.audio_in_ms)!=null?mt:e.duration_ms)||
0)/1e3*t.audio_tokens_per_second,u=!0),r===null&&e.audio_out_ms!=null&&t.audio_output!=null&&(_=(costTokenNumber(
e.audio_out_ms)||0)/1e3*t.audio_tokens_per_second,u=!0));const C=costTokenNumber(e.cache_read_tokens)||
0,L=costTokenNumber(e.cache_write_tokens)||0,F=["5m","1h","30m","12h"],B=F.map(Se=>costTokenNumber(e[`\
cache_write_${Se}_tokens`])||0),N=Math.max(L,B.reduce((Se,he)=>Se+he,0)),P=Math.max(0,c-C-N),I=n?t.long_input:
(It=t.text_input)!=null?It:t.input,T=n?t.long_output:t.output,A=n&&(sn=t.long_cached_input)!=null?sn:
t.cached_input,O=t.cache_write_multipliers||{},D=i&&(jt=t.batch_multiplier)!=null?jt:1,H=a?.5:1,R=D*
H,G=i?(Ot=t.batch_cached_multiplier)!=null?Ot:D:a?(Nt=t.flex_cached_multiplier)!=null?Nt:H:1,V=A!=null&&
R>0?G/R:1,W=Math.max(0,N-B.reduce((Se,he)=>Se+he,0)),X=Object.values(O),ae=costTokenNumber(e.cache_storage_tokens),
Q=costTokenNumber(e.cache_storage_ttl_seconds),se=ae!==null&&Q!==null&&t.cache_storage_per_hour!=null;
let ce=!!e.pricing_incomplete||!!t.pricing_unlisted||C+N>c||!!e.explicit_cache&&!se;C&&A==null&&(ce=
!0);let ke=0,me=0,ue=0,le=0,ye=0,Te=0,fe=0,He=0,Be=0,Ie=0;if(m!==null||g!==null||b!==null){const Se=costTokenNumber(
e.cached_text_tokens),he=costTokenNumber(e.cached_image_tokens),Ce=costTokenNumber(e.cached_audio_tokens),
De=Se!==null||he!==null||Ce!==null;let tt=Math.max(0,(g||0)-(Se||0)),it=Math.max(0,(b||0)-(he||0)),ct=Math.
max(0,(m||0)-(Ce||0)),ft=tt+it+ct-P;if(ft>0){const _n=Math.min(tt,ft);tt-=_n,ft-=_n;const En=Math.min(
it,ft);it-=En,ft-=En;const $n=Math.min(ct,ft);ct-=$n}const kn=Math.max(0,P-tt-it-ct),Qt=(Rt=t.image_input)!=
null?Rt:I,Zt=(Ut=t.audio_input)!=null?Ut:I;ke=tt*I+it*Qt+ct*Zt+kn*I,me=tt*((an=t.max_input)!=null?an:
I)+it*Qt+ct*Zt+kn*((Jt=t.max_input)!=null?Jt:I),De?(ue+=((Se||0)*(A!=null?A:I)+(he||0)*((ie=(Mt=t.cached_image_input)!=
null?Mt:A)!=null?ie:Qt)+(Ce||0)*((Fe=(Me=t.cached_audio_input)!=null?Me:A)!=null?Fe:Zt))*V,le+=((Se||
0)*(A!=null?A:I)+(he||0)*((bt=(Ne=t.cached_image_input)!=null?Ne:A)!=null?bt:Qt)+(Ce||0)*((Ct=(vt=t.
cached_audio_input)!=null?vt:A)!=null?Ct:Zt))*V,fe=(Se||0)*I+(he||0)*Qt+(Ce||0)*Zt,He=(Se||0)*((lt=t.
max_input)!=null?lt:I)+(he||0)*Qt+(Ce||0)*Zt):(ue+=C*(A!=null?A:I)*V,le+=C*((ht=(Tt=t.max_cached_input)!=
null?Tt:A)!=null?ht:I)*V,fe=C*I,He=C*((et=t.max_input)!=null?et:I))}else if(k!==null)ke=k*((Gt=t.audio_input)!=
null?Gt:I),me=ke;else{const Se=Math.max((pn=t.max_input)!=null?pn:I,...t.unit==="image"&&t.image_input!=
null?[t.image_input]:[]);ke=P*I,me=P*(n?I:Se),ue=C*(A!=null?A:I)*V,le=C*(n?A!=null?A:I:(Ft=(Bt=t.max_cached_input)!=
null?Bt:A)!=null?Ft:I)*V,fe=C*I,He=C*(n?I:Se)}N>0&&(Be=N*I,Ie=N*(n?I:(on=t.max_input)!=null?on:I));for(let Se=0;Se<
F.length;Se++){const he=O[F[Se]];B[Se]&&he==null&&(ce=!0),ye+=B[Se]*I*(he!=null?he:1),Te+=B[Se]*(n?I:
(Xt=t.max_input)!=null?Xt:I)*(he!=null?he:1)}W&&(ce=!0,ye+=W*I*(X.length?Math.min(...X):1),Te+=W*(n?
I:(Yt=t.max_input)!=null?Yt:I)*(X.length?Math.max(...X):1));let re=0,ve=0,Oe=0;if(v!==null&&t.image_output!=
null){const Se=Math.max(0,d-v);re=Se*T+v*t.image_output,ve=Se*((xn=t.max_output)!=null?xn:T)+v*t.image_output}else if(y!==
null&&t.audio_output!=null){const Se=Math.max(0,d-y);re=Se*T+y*t.audio_output,ve=Se*((Ue=t.max_output)!=
null?Ue:T)+y*t.audio_output}else if(_!==null&&t.audio_output!=null)re=_*t.audio_output,ve=re;else if(t.
image_per_image&&e.images!=null){const Se=costTokenNumber(e.images)||0,he=String(e.resolution||"").toLowerCase(),
Ce=t.image_per_image,De=(ze=Ce[he])!=null?ze:Ce.default,tt=Object.values(Ce).filter(ft=>typeof ft=="\
number"),it=De!=null?De:tt.length?Math.min(...tt):0,ct=De!=null?De:tt.length?Math.max(...tt):0;if(Se>
0){u=!0,Oe=Se*it;const ft=v!==null?Math.max(0,d-v):r!==null&&t.image_output!=null?0:d;re=ft*T,ve=ft*
((yt=t.max_output)!=null?yt:T)+Se*Math.max(0,ct-it)*1e6}}else t.image_output!=null&&d>0?(re=d*T,ve=d*
t.image_output,ce=!0):(re=d*T,ve=d*((Dt=t.max_output)!=null?Dt:T));const Ge=isDefinitelyDeepSeekOffPeak(
e,t),ge=emptyCostBreakdown();addBreakdownPart(ge,"input",ke/1e6*R,(Ge?ke:me)/1e6*R),addBreakdownPart(
ge,"cache_read",ue/1e6*R,(Ge?ue:le)/1e6*R),addBreakdownPart(ge,"cache_write",ye/1e6*R,(Ge?ye:Te)/1e6*
R),addBreakdownPart(ge,"output",(re/1e6+Oe)*R,((Ge?re:ve)/1e6+Oe)*R);let de=ge.input.low+ge.cache_read.
low+ge.cache_write.low+ge.output.low,dt=ge.input.high+ge.cache_read.high+ge.cache_write.high+ge.output.
high;if(se){const Se=ae*t.cache_storage_per_hour*(Q/3600)/1e6;de+=Se,dt+=Se,addBreakdownPart(ge,"cac\
he_storage",Se,Se)}let Ye=!1;const ot=t.tool_rates||{},kt=l((Se,he)=>{if(!Se)return;if(ot[he]==null){
ce=!0;return}const Ce=Se*ot[he];de+=Ce,dt+=Ce,addBreakdownPart(ge,"tools",Ce,Ce)},"add"),qe=costTokenNumber(
e.web_search_calls)||0;if(kt(qe,e.search_preview?"web_search_preview":"web_search"),qe&&!e.search_preview&&
t.search_content_tokens){const Se=qe*t.search_content_tokens*I/1e6;de+=Se,dt+=Se,addBreakdownPart(ge,
"tools",Se,Se)}kt(costTokenNumber(e.file_search_calls),"file_search");const rt=costTokenNumber(e.grounding_queries)||
0;kt(ot.grounding_prompt!=null?Math.min(1,rt):rt,ot.grounding_prompt!=null?"grounding_prompt":"groun\
ding_query");const Qe=costTokenNumber(e.code_execution_calls)||0;if(Qe&&!e.code_execution_free)if(t.
provider==="openai"){const Se=((mn=costTokenNumber(e.container_sessions))!=null?mn:1)*(costTokenNumber(
e.container_memory_gb)||1);if(Se&&ot.container_session!=null&&ot.container_session_minimum!=null){const he=Se*
ot.container_session_minimum,Ce=Se*ot.container_session;de+=he,dt+=Ce,addBreakdownPart(ge,"tools",he,
Ce)}else kt(Se,"container_session");ce=!0}else t.provider==="anthropic"?(kt(1,"code_execution_minimu\
m"),ce=!0,Ye=!0):kt(Qe,"code_execution");const Pt=(fe+Be)/1e6*R,Kt=(Ge?fe+Be:He+Ie)/1e6*R,qt=ge.cache_read.
low+ge.cache_write.low+ge.cache_storage.low,Ke=ge.cache_read.high+ge.cache_write.high+ge.cache_storage.
high,gt=Pt-qt,We=Kt-Ke,St=C>0&&A!=null||N>0||se,ut={low:Math.min(gt,We),high:Math.max(gt,We),without_cache_low:Math.
max(0,de+gt),without_cache_high:Math.max(0,dt+We),active:St,calls:St?1:0};return{low:de,high:dt,incomplete:ce,
lowerBound:Ye,derived:u,breakdown:ge,cache_saving:ut}}l(requestTokenCost,"requestTokenCost");const USAGE_COST_PERIODS=[
{id:"1d",label:"1\u65E5\u4EE5\u5185"},{id:"7d",label:"7\u65E5\u4EE5\u5185"},{id:"14d",label:"2\u9031\u9593\u4EE5\u5185"},
{id:"1m",label:"1\u304B\u6708\u4EE5\u5185"},{id:"3m",label:"3\u304B\u6708\u4EE5\u5185"},{id:"1y",label:"\
1\u5E74\u9593"}];let usageCostPeriod="1m",usageCostLoadedPeriod=null,usageCostRequest=0,usageCostPendingData=null;
function usageCostElements(){return{panel:get("tab-usage"),status:get("usage-cost-status"),total:get(
"usage-cost-total"),jpy:get("usage-cost-jpy"),cacheSaving:get("usage-cost-cache-saving"),meta:get("u\
sage-cost-meta"),breakdown:get("usage-cost-breakdown"),note:get("usage-cost-note")}}l(usageCostElements,
"usageCostElements");function markUsageCostPeriod(e){document.querySelectorAll("#usage-period-button\
s [data-period]").forEach(t=>{const n=t.dataset.period===e;t.classList.toggle("is-active",n),t.setAttribute(
"aria-pressed",n?"true":"false")})}l(markUsageCostPeriod,"markUsageCostPeriod");function setUsageCostStatus(e){
const t=usageCostElements().status;t&&(t.textContent=e)}l(setUsageCostStatus,"setUsageCostStatus");function usageCostModelRows(e){
const t=new Map;for(const n of e||[]){if(!n)continue;const i=n.model||"\u30E2\u30C7\u30EB\u4E0D\u660E";
let a=t.get(i);a||(a={model:i,low:0,high:0,priced:0,unpriced:0,requests:0},t.set(i,a)),a.low+=Number(
n.low)||0,a.high+=Number(n.high)||0,a.requests++,n.priced?a.priced++:a.unpriced++}return[...t.values()].
sort((n,i)=>i.high-n.high||i.low-n.low)}l(usageCostModelRows,"usageCostModelRows");function usageCostKeyRows(e){
const t=new Map;for(const n of e||[]){if(!n)continue;const i=n.api_key_id||"unknown",a=n.api_key_label||
"\u672A\u8A18\u9332\uFF08\u30AD\u30FC\u672A\u8A2D\u5B9A\uFF09";let o=t.get(i);o||(o={key:i,label:a,low:0,
high:0,priced:0,unpriced:0,requests:0,inferred:0},t.set(i,o)),o.low+=Number(n.low)||0,o.high+=Number(
n.high)||0,o.requests++,n.priced?o.priced++:o.unpriced++,n.api_key_inferred&&o.inferred++}return[...t.
values()].sort((n,i)=>i.high-n.high||i.low-n.low)}l(usageCostKeyRows,"usageCostKeyRows");function appendUsageCostBreakdownSection(e,t,n,i,a){
if(!n.length)return;const o=document.createElement("div");o.className="text-[11px] font-bold text-gr\
ay-400 mt-3",o.textContent=t,e.appendChild(o),n.forEach(r=>{const c=document.createElement("div");c.
className="border-t border-gray-700/60 py-1.5";const d=document.createElement("div");d.className="fl\
ex justify-between gap-3";const u=document.createElement("span");u.className="font-mono text-[11px] \
break-all",u.textContent=i(r);const m=document.createElement("span");m.className="font-mono text-[11\
px] shrink-0",m.textContent=costAmountText(r)+(r.unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":
""),d.append(u,m),c.appendChild(d);const g=document.createElement("div");g.className="text-[10px] te\
xt-gray-400",g.textContent=a(r),c.appendChild(g),e.appendChild(c)})}l(appendUsageCostBreakdownSection,
"appendUsageCostBreakdownSection");function costBreakdownRows(e){return e?COST_BREAKDOWN_KEYS.map(({
key:t,label:n})=>{const i=e[t],a=Number(i==null?void 0:i.low)||0,o=Number(i==null?void 0:i.high)||0;
return{key:t,label:n,low:a,high:o,priced:a>0||o>0}}).filter(t=>t.priced):[]}l(costBreakdownRows,"cos\
tBreakdownRows");function costBreakdownInlineText(e){const t=costBreakdownRows(e);return t.length?t.
map(n=>`${n.label} ${costAmountText(n)}`).join(" \xB7 "):""}l(costBreakdownInlineText,"costBreakdown\
InlineText");function appendCostBreakdownSummary(e,t,n=costJpyRate){const i=costBreakdownRows(t);if(!i.
length)return;const a=document.createElement("div");a.className="pt-2 border-t border-gray-700 space\
-y-1";const o=document.createElement("div");o.className="text-[11px] font-bold text-gray-300",o.textContent=
"\u8CBB\u7528\u306E\u5185\u8A33",a.appendChild(o);for(const r of i){const c=document.createElement("\
div");c.className="flex justify-between gap-3 text-[11px]";const d=document.createElement("span");d.
className="text-gray-300",d.textContent=r.label;const u=document.createElement("span");u.className="\
font-mono text-gray-200 shrink-0";const m=n?costItemJpyText(r,n):"";u.textContent=m?`${costAmountText(
r)} (${m})`:costAmountText(r),c.append(d,u),a.appendChild(c)}e.appendChild(a)}l(appendCostBreakdownSummary,
"appendCostBreakdownSummary");function renderUsageCostBreakdown(e,t=[],n=[]){const i=usageCostElements().
breakdown;i&&(i.replaceChildren(),appendUsageCostBreakdownSection(i,"\u9805\u76EE\u5225",n,a=>a.label,
a=>(costJpyRate?costItemJpyText(a,costJpyRate):"")||"\u8CBB\u7528\u5185\u8A33"),appendUsageCostBreakdownSection(
i,"API\u30AD\u30FC\u5225",t,a=>a.label,a=>`API ${a.requests}\u56DE \xB7 \u7B97\u5B9A ${a.priced}\u56DE`+
(a.unpriced?` \xB7 \u672A\u7B97\u5165 ${a.unpriced}\u56DE`:"")+(a.inferred?" \xB7 \u4E00\u90E8\u73FE\u5728\u306E\u8A2D\u5B9A\u304B\u3089\u63A8\u5B9A":
"")),appendUsageCostBreakdownSection(i,"\u30E2\u30C7\u30EB\u5225",e,a=>a.model,a=>`API ${a.requests}\
\u56DE \xB7 \u7B97\u5B9A ${a.priced}\u56DE`+(a.unpriced?` \xB7 \u672A\u7B97\u5165 ${a.unpriced}\u56DE`:
"")))}l(renderUsageCostBreakdown,"renderUsageCostBreakdown");function renderUsageCostSummary(e){const t=usageCostElements();
if(!t.panel||!e)return;if(!costPricing){usageCostPendingData=costPricingFailed?null:e,setUsageCostStatus(
`\u8CBB\u7528\u4E88\u60F3: ${costPricingFailed?"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`);
return}usageCostPendingData=null;const n=Array.isArray(e.messages)?e.messages:[],i=estimateConversationCost(
n,costPricing,n);if(t.total&&(t.total.textContent=costAmountText(i)+(i.unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":
""),t.total.title=COST_ESTIMATE_NOTE),t.jpy&&fillCostEstimateJpy(t.jpy,i),t.cacheSaving&&fillCostCacheSaving(
t.cacheSaving,i),t.meta){const a=[`\u56DE\u7B54 ${e.answers}\u4EF6`,`API\u547C\u3073\u51FA\u3057 ${i.
requests}\u56DE`];i.inferred&&a.push(`\u5C65\u6B74\u304B\u3089\u63A8\u5B9A ${i.inferred}\u4EF6`),i.unpriced&&
a.push(`\u4E00\u90E8\u672A\u7B97\u5165 ${i.unpriced}\u4EF6`),e.unreadable&&a.push(`\u4F7F\u7528\u91CF\u672A\u53D6\u5F97 ${e.
unreadable}\u4EF6`),e.truncated&&a.push("\u4EF6\u6570\u304C\u591A\u3044\u305F\u3081\u76F4\u8FD1\u5206\u306E\u307F"),
t.meta.textContent=a.join(" \xB7 ")}renderUsageCostBreakdown(usageCostModelRows(i.items),usageCostKeyRows(
i.items),costBreakdownRows(i.breakdown)),setUsageCostStatus(""),t.note&&t.note.classList.remove("hid\
den")}l(renderUsageCostSummary,"renderUsageCostSummary");function loadUsageCostSummary(e=usageCostPeriod){
const t=usageCostElements();if(!t.panel||(usageCostPeriod=USAGE_COST_PERIODS.some(i=>i.id===e)?e:"1m",
markUsageCostPeriod(usageCostPeriod),usageCostLoadedPeriod===usageCostPeriod&&t.total&&t.total.textContent&&
!costPricingFailed))return;const n=++usageCostRequest;setUsageCostStatus("\u96C6\u8A08\u4E2D\u2026"),
fetch(`/api/usage/costs?period=${encodeURIComponent(usageCostPeriod)}`,{credentials:"same-origin",headers:{
Accept:"application/json"}}).then(i=>{if(!i.ok)throw new Error("usage_unavailable");return i.json()}).
then(i=>{n===usageCostRequest&&(usageCostLoadedPeriod=usageCostPeriod,renderUsageCostSummary(i))}).catch(
()=>{n===usageCostRequest&&setUsageCostStatus("\u96C6\u8A08\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002")})}
l(loadUsageCostSummary,"loadUsageCostSummary");function refreshUsageCostSummary(){usageCostLoadedPeriod=
null,loadUsageCostSummary(usageCostPeriod)}l(refreshUsageCostSummary,"refreshUsageCostSummary");function selectUsageCostPeriod(e){
if(usageCostPeriod===e&&usageCostLoadedPeriod===e){markUsageCostPeriod(e);return}usageCostLoadedPeriod=
null,loadUsageCostSummary(e)}l(selectUsageCostPeriod,"selectUsageCostPeriod");const MATH_STEPS_HEADING_RE=/^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*(\d+)\s*(.*)$/i,
MATH_STEPS_SUBHEADING_RE=/^\s{0,3}#{3,6}\s+(.+?)\s*#*\s*$/,MATH_STEPS_PROBLEM_LABEL_RE=/^【([^】]{1,24})】\s*(.*)$/,
MATH_STEPS_PROBLEM_TOKEN_RE=/(?:大問|小問|問題|問|基礎問|演習|練習|例題|類題|発展|確認|チェック|\d|[（(][0-9a-zA-ZivxIVX]+[）)])/,
MATH_STEPS_MAX_SIMPLIFY_DEPTH=4,MATH_STEPS_DEFAULT_CONFIG=Object.freeze({basics:!1,level:"easy",step_size:"\
normal",diagrams:"auto",animation:!0}),MATH_STEPS_PROGRESS_ROUTE="/api/math_steps/progress",MATH_STEPS_SIMPLIFY_ROUTE="\
/api/math_steps/simplify",MATH_STEPS_SVG_MAX_CHARS=3e5,MATH_STEPS_MAX_EXPANDED_PER_STEP=24,MATH_STEPS_MAX_DISPLAY_STEPS=120,
MATH_STEPS_LONG_PRESS_MS=550,mathStepsUiState={master:!1,enabled:!1,config:Object.assign({},MATH_STEPS_DEFAULT_CONFIG),
loaded:!1,modalBusy:!1},mathStepsRootState=new WeakMap,mathStepsTextByRoot=new WeakMap,mathStepsProgressTimers=new WeakMap,
mathStepsProgressInFlight=new WeakSet,mathStepsProgressPending=new WeakSet;function clampMathStepsIndex(e,t){
const n=Math.floor(Number(e));if(!Number.isFinite(n)||n<0)return 0;const i=Math.max(0,Number(t)||0);
return Math.min(n,i)}l(clampMathStepsIndex,"clampMathStepsIndex");function normalizeMathStepsConfig(e){
let t=e;if(typeof t=="string")try{t=JSON.parse(t)}catch{t=null}const n=t&&typeof t=="object"?t:{},i=[
"easy","normal","detailed"].includes(String(n.level||""))?String(n.level):MATH_STEPS_DEFAULT_CONFIG.
level,a=["small","normal","large"].includes(String(n.step_size||""))?String(n.step_size):MATH_STEPS_DEFAULT_CONFIG.
step_size,o=["auto","off"].includes(String(n.diagrams||""))?String(n.diagrams):MATH_STEPS_DEFAULT_CONFIG.
diagrams;return{basics:n.basics===!0,level:i,step_size:a,diagrams:o,animation:n.animation!==!1}}l(normalizeMathStepsConfig,
"normalizeMathStepsConfig");function clampMathStepsDepth(e,t=1){const n=Math.floor(Number(e));return!Number.
isFinite(n)||n<1?t:Math.min(n,MATH_STEPS_MAX_SIMPLIFY_DEPTH)}l(clampMathStepsDepth,"clampMathStepsDe\
pth");function normalizeMathStepsExpanded(e){const t={};return!e||typeof e!="object"||Array.isArray(
e)||Object.keys(e).forEach(n=>{if(!/^\d{1,4}$/.test(String(n)))return;const i=e[n];if(!Array.isArray(
i))return;const a=[];i.slice(0,MATH_STEPS_MAX_EXPANDED_PER_STEP).forEach(o=>{if(!o||typeof o!="objec\
t")return;const r=typeof o.body=="string"?o.body:"";if(!r.trim())return;const d={title:(typeof o.title==
"string"?o.title:"").trim(),body:r,depth:clampMathStepsDepth(o.depth,1)};o.mode==="why"&&(d.mode="wh\
y"),a.push(d)}),a.length&&(t[String(n)]=a)}),t}l(normalizeMathStepsExpanded,"normalizeMathStepsExpan\
ded");function normalizeMathStepsMessageState(e){let t=e;if(typeof t=="string")try{t=JSON.parse(t)}catch{
t=null}const n=t&&typeof t=="object"&&!Array.isArray(t)?t:{},i={};n.simplified&&typeof n.simplified==
"object"&&!Array.isArray(n.simplified)&&Object.keys(n.simplified).forEach(r=>{const c=n.simplified[r];
typeof c=="string"&&c.trim()&&(i[String(r)]=c)});const a=n.simplify_source_id,o=a!=null&&typeof a!="\
boolean"?Math.floor(Number(a)):0;return{current:clampMathStepsIndex(n.current,MATH_STEPS_MAX_DISPLAY_STEPS),
max_reached:clampMathStepsIndex(n.max_reached,MATH_STEPS_MAX_DISPLAY_STEPS),simplified:i,expanded:normalizeMathStepsExpanded(
n.expanded),simplify_source_id:Number.isFinite(o)&&o>0?o:null}}l(normalizeMathStepsMessageState,"nor\
malizeMathStepsMessageState");function splitMathStepProblemLabel(e){const t=String(e||"").trim(),n=t.
match(MATH_STEPS_PROBLEM_LABEL_RE);return n&&MATH_STEPS_PROBLEM_TOKEN_RE.test(n[1])?{problemLabel:n[1].
trim(),title:String(n[2]||"").trim()}:{problemLabel:"",title:t}}l(splitMathStepProblemLabel,"splitMa\
thStepProblemLabel"),window.splitMathStepProblemLabel=splitMathStepProblemLabel;function buildMathStepsDisplaySteps(e,t){
const n=[],i=Array.isArray(e)?e:[],a=t&&typeof t=="object"?t:{};return i.forEach(o=>{const r=splitMathStepProblemLabel(
o.title||""),c=a[String(o.index)];if(Array.isArray(c)&&c.length){c.forEach((d,u)=>{const m=splitMathStepProblemLabel(
d.title||"");n.push({index:n.length,sourceIndex:o.index,partIndex:u,partCount:c.length,depth:clampMathStepsDepth(
d.depth,1),mode:d.mode==="why"?"why":"",expanded:!0,problemLabel:m.problemLabel||r.problemLabel,title:m.
problemLabel?m.title:String(d.title||r.title||""),body:String(d.body||"")})});return}n.push({index:n.
length,sourceIndex:o.index,partIndex:null,partCount:0,depth:0,mode:"",expanded:!1,problemLabel:r.problemLabel,
title:r.title,body:o.body||""})}),n.length>MATH_STEPS_MAX_DISPLAY_STEPS&&(n.length=MATH_STEPS_MAX_DISPLAY_STEPS),
n}l(buildMathStepsDisplaySteps,"buildMathStepsDisplaySteps");function parseMathSteps(e){const t=String(
e||"").replace(/\r\n?/g,`
`),n=[],i=[];let a=null,o=null;const r=t.split(`
`);for(const u of r){if(o){const m=u.trim();m.length>=o.length&&m[0]===o[0]&&/^(`+|~+)$/.test(m)&&(o=
null)}else{const m=u.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);if(m&&!(m[1][0]==="`"&&m[2].includes("`"))){
o=m[1],(a?a.body:i).push(u);continue}const g=u.match(MATH_STEPS_HEADING_RE);if(g){a&&n.push(a),a={index:n.
length,number:Number(g[1])||n.length+1,title:String(g[2]||"").trim(),body:[]};continue}}(a?a.body:i).
push(u)}a&&n.push(a);const c=n.map((u,m)=>({index:m,number:u.number,title:u.title,body:u.body.join(`\

`).replace(/^\s*\n+/,"").replace(/\n+\s*$/,"")})),d=i.join(`
`).trim();return c.length&&d&&(c[0].body=`${d}

${c[0].body}`.trim()),{steps:c,preamble:d,hasSteps:c.length>0}}l(parseMathSteps,"parseMathSteps"),window.
parseMathSteps=parseMathSteps;function mathStepsReducedMotion(){try{return!!(window.matchMedia&&window.
matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{return!1}}l(mathStepsReducedMotion,"ma\
thStepsReducedMotion");function classifyMathStepSectionHeading(e){const t=String(e||"").replace(/^\*+|\*+$/g,
"").replace(/[：:]\s*$/,"").trim();return t?/^(?:最終的な?)?(?:答え|答えの確認|解答の確認|結論)(?:$|[\s（(：:・／/])/.
test(t)?{kind:"answer",label:t}:/^(?:ノートに書く(?:式|こと|手順|計算|証明)?|計算|途中式|式変形|式|書き直す式|証明|解答)(?:$|[\s（(：:・／/])/.
test(t)?{kind:"calc",label:t}:/^(?:説明|解説|考え方|ポイント|見取り図|方針|作戦|公式|例|具体例|確認|理由|メモ|おさらい|前提)(?:$|[\s（(：:・／/])/.
test(t)?{kind:"explain",label:t}:null:null}l(classifyMathStepSectionHeading,"classifyMathStepSection\
Heading");function parseMathStepSections(e){const t=String(e||"").replace(/\r\n?/g,`
`);if(!t.trim())return null;const n=[],i=[];let a=null,o=null;for(const u of t.split(`
`)){if(o){const m=u.trim();m.length>=o.length&&m[0]===o[0]&&/^(`+|~+)$/.test(m)&&(o=null)}else{const m=u.
match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);if(m&&!(m[1][0]==="`"&&m[2].includes("`"))){o=m[1],(a?a.lines:i).
push(u);continue}const g=u.match(MATH_STEPS_SUBHEADING_RE),b=g?classifyMathStepSectionHeading(g[1]):
null;if(b){a&&n.push(a),a={kind:b.kind,label:b.label,lines:[]};continue}}(a?a.lines:i).push(u)}if(a&&
n.push(a),!n.length)return null;const r=[],c=i.join(`
`).trim();let d=!1;return n.forEach(u=>{let m=u.lines.join(`
`).trim();m&&(c&&!d&&(u.kind==="explain"?(m=`${c}

${m}`,d=!0):(r.push({kind:"explain",label:"\u8AAC\u660E",body:c}),d=!0)),r.push({kind:u.kind,label:u.
label,body:m}))}),c&&!d&&r.push({kind:"explain",label:"\u8AAC\u660E",body:c}),r.length?r:null}l(parseMathStepSections,
"parseMathStepSections"),window.parseMathStepSections=parseMathStepSections;function renderMathStepsBodyHtml(e){
const t=String(e||"").trim(),n=typeof window.normalizeMathStepSlashFractions=="function"?window.normalizeMathStepSlashFractions(
t):t;if(!n)return'<div class="math-steps-empty">\u3053\u306E\u30B9\u30C6\u30C3\u30D7\u306E\u672C\u6587\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059\u2026</div>';
const i=parseMathStepSections(n);if(!i)return`<div class="math-steps-plain">${sanitizeMarkdownHtml(n)}\
</div>`;const a={explain:"fa-comment-dots",calc:"fa-pen",answer:"fa-check-circle"};return'<div class\
="math-steps-sections">'+i.map(o=>{const r=a[o.kind]||"fa-comment-dots";return`<section class="math-\
steps-sec math-steps-sec-${o.kind}" data-sec-kind="${o.kind}"><div class="math-steps-sec-head"><i cl\
ass="fas ${r}" aria-hidden="true"></i><span class="math-steps-sec-label">${escapeHtml(o.label)}</spa\
n></div><div class="math-steps-sec-body">${sanitizeMarkdownHtml(o.body)}</div></section>`}).join("")+
"</div>"}l(renderMathStepsBodyHtml,"renderMathStepsBodyHtml");function sanitizeMathSvgMarkup(e){const t=String(
e||"").trim();if(!t||t.length>MATH_STEPS_SVG_MAX_CHARS||!/^<svg[\s>]/i.test(t.replace(/^(?:<\?xml[\s\S]*?\?>\s*|<!--[\s\S]*?-->\s*|<!DOCTYPE[^>]*>\s*)*/i,
"")))return"";let n=null;try{n=new DOMParser().parseFromString(t,"image/svg+xml")}catch{return""}if(!n||
!n.documentElement||n.querySelector("parsererror"))return"";const i=n.documentElement;if(String(i.nodeName||
"").toLowerCase()!=="svg")return"";const a=mathStepsReducedMotion()||mathStepsUiState.config.animation===
!1,o=new Set(["script","foreignobject","iframe","object","embed","image","video","audio"]),r=new Set(
["animate","animatetransform","animatemotion","set","discard"]),c=l(u=>{!u||!u.childNodes||Array.from(
u.childNodes).forEach(m=>{if(m.nodeType===1){const g=String(m.nodeName||"").toLowerCase();if(o.has(g)||
a&&r.has(g)){m.remove();return}if(g==="style"){const b=m.textContent||"";if(/@import|url\(\s*["']?\s*(?:https?:)?\/\//i.
test(b)){m.remove();return}if(a&&/@keyframes|animation/i.test(b)){m.remove();return}}Array.from(m.attributes||
[]).forEach(b=>{const y=String(b.name||"").toLowerCase(),v=String(b.value||"");if(y.startsWith("on")){
m.removeAttribute(b.name);return}(y==="href"||y==="xlink:href")&&!/^#/.test(v.trim())&&m.removeAttribute(
b.name),a&&/animation(-name|-duration|-iteration-count)?$/.test(y)&&m.removeAttribute(b.name),y==="s\
tyle"&&/url\(\s*["']?\s*(?:https?:)?\/\//i.test(v)&&m.removeAttribute(b.name)}),c(m)}})},"walk");c(i);
let d="";try{d=new XMLSerializer().serializeToString(i)}catch{return""}return/^<svg[\s>]/i.test(d)?d:
""}l(sanitizeMathSvgMarkup,"sanitizeMathSvgMarkup");function buildMathSvgRenderHtml(e){const t=sanitizeMathSvgMarkup(
e);if(!t)return"";let n=t.replace(/<svg\b([^>]*)>/i,(o,r)=>{let c=r;return/\sxmlns\s*=/i.test(c)||(c=
` xmlns="http://www.w3.org/2000/svg"${c}`),/\bxlink:/i.test(t)&&!/\sxmlns:xlink\s*=/i.test(c)&&(c=` \
xmlns:xlink="http://www.w3.org/1999/xlink"${c}`),`<svg${c}>`});const i=`data:image/svg+xml;charset=u\
tf-8,${encodeURIComponent(n)}`,a=hashString(t);return`<span class="mathsvg-render" data-svg-key="${escapeHtml(
a)}"><img src="${i}" alt="\u56F3" loading="lazy" decoding="async"></span>`}l(buildMathSvgRenderHtml,
"buildMathSvgRenderHtml"),window.buildMathSvgRenderHtml=buildMathSvgRenderHtml;function mathStepsStateAttr(e){
try{return escapeHtml(JSON.stringify(e||{}))}catch{return""}}l(mathStepsStateAttr,"mathStepsStateAtt\
r");function mathStepsStepMarkdown(e,t){const n=e.steps[t];if(!n)return"";if(n.expanded)return n.body;
const i=e.simplified?e.simplified[String(n.sourceIndex)]:"",a=e.showOriginal&&e.showOriginal.has(t);
return i&&!a?i:n.body}l(mathStepsStepMarkdown,"mathStepsStepMarkdown");function mathStepsCanRestore(e,t){
if(!e)return!1;if(e.simplifySourceId&&Number(e.simplifySourceId)>0)return!0;const n=e.steps[t];return n?
n.expanded?!0:!!((e.simplified?e.simplified[String(n.sourceIndex)]:"")&&!e.showOriginal.has(t)):!1}l(
mathStepsCanRestore,"mathStepsCanRestore");function mathStepsTotalLabel(e){const t=e.steps.length;return`${e.
current+1} / ${t}${e.streaming?"+":""}`}l(mathStepsTotalLabel,"mathStepsTotalLabel");function mathStepsPendingNext(e){
return!!e.streaming&&e.current>=e.steps.length-1}l(mathStepsPendingNext,"mathStepsPendingNext");function mathStepsBadgeText(e){
if(!e||!e.expanded)return"";const t=e.depth>=2?` Lv.${e.depth}`:"",n=e.partCount>1?` ${(e.partIndex||
0)+1}/${e.partCount}`:"";return`${e.mode==="why"?"\u7406\u7531\u3092\u8FFD\u52A0":"\u3084\u3055\u3057\u3044\u8AAC\u660E"}${t}${n}`}
l(mathStepsBadgeText,"mathStepsBadgeText");function buildMathStepsAllBodyHtml(e){return'<div class="\
math-steps-all-list">'+e.steps.map((t,n)=>{const i=mathStepsStepMarkdown(e,n),a=n===e.current?" is-c\
urrent":"",o=`\u30B9\u30C6\u30C3\u30D7 ${n+1}`,r=t.problemLabel?`<span class="math-steps-problem-bad\
ge">${escapeHtml(t.problemLabel)}</span>`:"",c=mathStepsBadgeText(t),d=c?`<span class="math-steps-ba\
dge">${escapeHtml(c)}</span>`:"",u=t.title?`<span class="math-steps-all-title">${escapeHtml(t.title)}\
</span>`:"";return`<div class="math-steps-all-item${a}" data-step-index="${n}"><button type="button"\
 class="math-steps-all-head" data-math-steps-action="jump" data-step-index="${n}" title="\u3053\u306E\u30B9\u30C6\u30C3\u30D7\u30921\u3064\u305A\u3064\
\u8868\u793A\u3067\u958B\u304F"><span class="math-steps-all-num">${o}</span>${r}${d}${u}<span class=\
"math-steps-all-jump">\u3053\u3053\u304B\u3089</span></button><div class="prose prose-invert text-sm break-words math-st\
eps-prose">${renderMathStepsBodyHtml(i)}</div></div>`}).join("")+"</div>"}l(buildMathStepsAllBodyHtml,
"buildMathStepsAllBodyHtml");function buildMathStepsHtml(e,t={}){const n=parseMathSteps(e);if(!n.steps.
length)return"";const i=normalizeMathStepsMessageState(t.state||{}),a=n.steps,o=buildMathStepsDisplaySteps(
a,i.expanded),r={originalSteps:a,expanded:Object.assign({},i.expanded),steps:o,current:clampMathStepsIndex(
t.current!==void 0?t.current:i.current,o.length-1),maxReached:Math.max(i.max_reached,i.current),simplified:Object.
assign({},i.simplified),simplifySourceId:i.simplify_source_id||null,showOriginal:new Set,showAll:!!t.
showAll,streaming:!!t.streaming},c=r.steps[r.current],d=mathStepsStepMarkdown(r,r.current),u=mathStepsCanRestore(
r,r.current),m=mathStepsPendingNext(r),g=r.current>=r.steps.length-1,b=g&&!m?"\u5B8C\u4E86":m?"\u6B21\u306E\u30B9\u30C6\u30C3\
\u30D7\u3092\u6E96\u5099\u4E2D\u2026":"\u308F\u304B\u3063\u305F\u3001\u6B21\u3078",y=m||g&&!m,v=t.messageId!==
void 0&&t.messageId!==null?String(t.messageId):"",k=t.jobId!==void 0&&t.jobId!==null?String(t.jobId):
"",_=r.steps.length>1,C=r.showAll?`\u5168 ${r.steps.length}${r.streaming?"+":""} \u30B9\u30C6\u30C3\u30D7`:
`\u30B9\u30C6\u30C3\u30D7 ${mathStepsTotalLabel(r)}`,L=r.showAll?buildMathStepsAllBodyHtml(r):`<div \
class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(d)}</div>`,
F=`<div class="math-steps-restore-wrap"${!r.showAll&&u?"":" hidden"}><button type="button" class="ma\
th-steps-restore" data-math-steps-action="restore">\u5143\u306E\u8AAC\u660E\u306B\u623B\u3059</button></div>`,
B={current:i.current,max_reached:i.max_reached,simplified:i.simplified,expanded:i.expanded};i.simplify_source_id&&
(B.simplify_source_id=i.simplify_source_id);const N=['data-math-steps-root="1"',`data-current="${r.current}\
"`,`data-max-reached="${r.maxReached}"`,`data-total="${r.steps.length}"`,`data-show-all="${r.showAll?
"1":"0"}"`,`data-streaming="${r.streaming?"1":"0"}"`,v?`data-message-id="${escapeHtml(v)}"`:"",k?`da\
ta-job-id="${escapeHtml(k)}"`:"",`data-math-steps-state="${mathStepsStateAttr(B)}"`].filter(Boolean).
join(" "),P=r.showAll?"":c.problemLabel||"",I=r.showAll?"":mathStepsBadgeText(c),T=r.showAll?100:Math.
max(0,Math.min(100,Math.round((r.current+1)/Math.max(1,r.steps.length)*100)));return`<div class="mat\
h-steps content-area" role="group" aria-label="\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u89E3\u8AAC" ${N}\
><div class="math-steps-header"><span class="math-steps-counter">${C}</span><span class="math-steps-\
problem-badge"${P?"":" hidden"}>${escapeHtml(P)}</span><span class="math-steps-badge"${I?"":" hidden"}\
>${escapeHtml(I)}</span><span class="math-steps-title">${r.showAll?"":escapeHtml(c.title||"")}</span\
>`+(_?`<button type="button" class="math-steps-toggle-all" data-math-steps-action="toggle-all" aria-\
pressed="${r.showAll?"true":"false"}">${r.showAll?"1\u3064\u305A\u3064":"\u3059\u3079\u3066\u8868\u793A"}\
</button>`:"")+`</div><div class="math-steps-progress" aria-hidden="true"><div class="math-steps-pro\
gress-fill" style="width:${T}%"></div></div><div class="math-steps-body" data-step-index="${r.current}\
" aria-live="polite">${L}</div>`+F+`<div class="math-steps-actions"${r.showAll?' style="display:none\
"':""}><button type="button" class="math-steps-next" data-math-steps-action="next"${y?' disabled ari\
a-disabled="true"':""}>${escapeHtml(b)}</button><div class="math-steps-sub-actions"><button type="bu\
tton" class="math-steps-prev" data-math-steps-action="prev"${r.current<=0?' disabled aria-disabled="\
true"':""}>\u524D\u3078</button><button type="button" class="math-steps-restart" data-math-steps-action="resta\
rt"${r.current<=0?' disabled aria-disabled="true"':""}>\u6700\u521D\u304B\u3089</button><button type="button" class="mat\
h-steps-why" data-math-steps-action="why"${r.streaming?' disabled aria-disabled="true"':""} title="\u30BF\
\u30C3\u30D7\u3067\u4ECA\u306E\u30B9\u30C6\u30C3\u30D7\u306B\u7406\u7531\u3092\u8FFD\u52A0\uFF0F\u9577\u62BC\u3057\u3067\u5168\u30B9\u30C6\u30C3\u30D7\u306B\u7406\u7531\u3092\u8FFD\u52A0"><i class="fas fa-circle-question" aria-hidden="true"></i>\u306A\u305C\u304B</butto\
n><button type="button" class="math-steps-simplify" data-math-steps-action="simplify"${r.streaming?'\
 disabled aria-disabled="true"':""} title="\u30BF\u30C3\u30D7\u3067\u4ECA\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u3084\u3055\u3057\u304F\uFF0F\u9577\u62BC\u3057\u3067\u5168\u30B9\u30C6\u30C3\u30D7\u3092\u3084\u3055\u3057\u304F"><i class="fas fa-wand-mag\
ic-sparkles" aria-hidden="true"></i>\u3082\u3063\u3068\u3084\u3055\u3057\u304F</button></div></div><div class="math-steps-status" role=\
"status" aria-live="polite"></div></div>`}l(buildMathStepsHtml,"buildMathStepsHtml"),window.buildMathStepsHtml=
buildMathStepsHtml;function buildMathStepsBubbleHtml(e,t={}){if(!parseMathSteps(e).steps.length)return"";
const i=t.mathSteps||{};return buildMathStepsHtml(e,{state:i.state,messageId:i.messageId,jobId:i.jobId,
streaming:!!i.streaming})}l(buildMathStepsBubbleHtml,"buildMathStepsBubbleHtml"),window.buildMathStepsBubbleHtml=
buildMathStepsBubbleHtml;function mathStepsRootCounterEl(e){return e?e.querySelector(".math-steps-co\
unter"):null}l(mathStepsRootCounterEl,"mathStepsRootCounterEl");function mathStepsStatus(e,t){const n=e?
e.querySelector(".math-steps-status"):null;n&&(n.textContent=String(t||""))}l(mathStepsStatus,"mathS\
tepsStatus");function getMathStepsRootState(e){if(!e)return null;let t=mathStepsRootState.get(e);if(t)
return t;const n=e.closest?e.closest(".message-bubble"):null,i=e.getAttribute("data-message-id")||(n?
n.getAttribute("data-message-id"):"")||"",a=e.getAttribute("data-job-id")||"";let o=mathStepsTextByRoot.
get(e)||"";if(!o&&i&&typeof messageStore=="object"&&messageStore&&(o=messageStore[i]||messageStore[String(
i)]||""),!o&&typeof allMessages!="undefined"&&Array.isArray(allMessages)){const m=allMessages.find(g=>g&&
(i&&String(g.id)===String(i)||a&&String(g.job_id||"")===String(a)));m&&typeof m.content=="string"&&(o=
m.content)}const r=parseMathSteps(o);if(!r.steps.length)return null;i&&!e.getAttribute("data-message\
-id")&&e.setAttribute("data-message-id",String(i)),mathStepsTextByRoot.set(e,String(o||""));const c=normalizeMathStepsMessageState(
e.getAttribute("data-math-steps-state")||""),d=r.steps,u=buildMathStepsDisplaySteps(d,c.expanded);return t=
{originalSteps:d,expanded:Object.assign({},c.expanded),steps:u,current:clampMathStepsIndex(e.getAttribute(
"data-current"),u.length-1),maxReached:Math.max(c.max_reached,clampMathStepsIndex(e.getAttribute("da\
ta-max-reached"),u.length-1)),simplified:Object.assign({},c.simplified),simplifySourceId:c.simplify_source_id||
null,showOriginal:new Set,showAll:e.getAttribute("data-show-all")==="1",streaming:e.getAttribute("da\
ta-streaming")==="1"},mathStepsRootState.set(e,t),t}l(getMathStepsRootState,"getMathStepsRootState");
function syncMathStepsChrome(e){const t=getMathStepsRootState(e);if(!e||!t||!t.steps.length)return;t.
current=clampMathStepsIndex(t.current,t.steps.length-1),t.steps.length<=1&&(t.showAll=!1);const n=t.
steps[t.current],i=mathStepsRootCounterEl(e);i&&(i.textContent=t.showAll?`\u5168 ${t.steps.length}${t.
streaming?"+":""} \u30B9\u30C6\u30C3\u30D7`:`\u30B9\u30C6\u30C3\u30D7 ${mathStepsTotalLabel(t)}`);const a=e.
querySelector(".math-steps-progress-fill");if(a){const N=t.showAll?100:Math.max(0,Math.min(100,Math.
round((t.current+1)/Math.max(1,t.steps.length)*100)));a.style.width=`${N}%`}const o=e.querySelector(
".math-steps-problem-badge");if(o){const N=t.showAll?"":n.problemLabel||"";o.textContent=N,o.hidden=
!N}const r=e.querySelector(".math-steps-badge");if(r){const N=t.showAll?"":mathStepsBadgeText(n);r.textContent=
N,r.hidden=!N}const c=e.querySelector(".math-steps-title");c&&(c.textContent=t.showAll?"":n.title||"");
const d=e.querySelector(".math-steps-header");let u=e.querySelector(".math-steps-toggle-all");t.steps.
length>1?(!u&&d&&(u=document.createElement("button"),u.type="button",u.className="math-steps-toggle-\
all",u.setAttribute("data-math-steps-action","toggle-all"),d.appendChild(u)),u&&(u.textContent=t.showAll?
"1\u3064\u305A\u3064":"\u3059\u3079\u3066\u8868\u793A",u.setAttribute("aria-pressed",t.showAll?"true":
"false"))):u&&u.remove();const m=mathStepsCanRestore(t,t.current);let g=e.querySelector(".math-steps\
-restore-wrap");if(!g){const N=e.querySelector(".math-steps-body");N&&N.parentNode&&(g=document.createElement(
"div"),g.className="math-steps-restore-wrap",g.innerHTML='<button type="button" class="math-steps-re\
store" data-math-steps-action="restore">\u5143\u306E\u8AAC\u660E\u306B\u623B\u3059</button>',N.insertAdjacentElement(
"afterend",g))}g&&(g.hidden=t.showAll||!m);const b=e.querySelector(".math-steps-actions");b&&(b.style.
display=t.showAll?"none":"");const y=mathStepsPendingNext(t),v=t.current>=t.steps.length-1,k=e.querySelector(
".math-steps-next");if(k){k.textContent=v&&!y?"\u5B8C\u4E86":y?"\u6B21\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u6E96\u5099\u4E2D\u2026":
"\u308F\u304B\u3063\u305F\u3001\u6B21\u3078";const N=y||v&&!y;k.disabled=N,k.setAttribute("aria-disa\
bled",N?"true":"false")}const _=e.querySelector(".math-steps-prev");if(_){const N=t.current<=0;_.disabled=
N,_.setAttribute("aria-disabled",N?"true":"false")}const C=e.querySelector(".math-steps-restart");if(C){
const N=t.current<=0;C.disabled=N,C.setAttribute("aria-disabled",N?"true":"false")}const L=e.querySelector(
".math-steps-simplify"),F=e.querySelector(".math-steps-why"),B=!!(e.dataset&&e.dataset.simplifying);
if(L&&!L.dataset.busy){const N=!!t.streaming||B;L.disabled=N,L.setAttribute("aria-disabled",N?"true":
"false")}if(F&&!F.dataset.busy){const N=!!t.streaming||B;F.disabled=N,F.setAttribute("aria-disabled",
N?"true":"false")}e.setAttribute("data-current",String(t.current)),e.setAttribute("data-max-reached",
String(t.maxReached)),e.setAttribute("data-total",String(t.steps.length)),e.setAttribute("data-show-\
all",t.showAll?"1":"0"),e.setAttribute("data-streaming",t.streaming?"1":"0")}l(syncMathStepsChrome,"\
syncMathStepsChrome"),window.syncMathStepsChrome=syncMathStepsChrome;function paintMathStepsRoot(e,t={}){
const n=getMathStepsRootState(e);if(!e||!n||!n.steps.length)return;typeof window.cancelMathStepsSimplifyReveal==
"function"&&window.cancelMathStepsSimplifyReveal(e),syncMathStepsChrome(e);const i=e.querySelector("\
.math-steps-body"),a=mathStepsStepMarkdown(n,n.current),o=t&&t.direction&&typeof window.captureMathStepsOutgoingPane==
"function"?window.captureMathStepsOutgoingPane(e,t.direction,t.releaseDx):null;if(i){const r=new Map;
i.querySelectorAll(".mathsvg-render[data-svg-key]").forEach(d=>{const u=d.getAttribute("data-svg-key");
u&&!r.has(u)&&r.set(u,d)}),i.setAttribute("data-step-index",String(n.current)),i.innerHTML=n.showAll?
buildMathStepsAllBodyHtml(n):`<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(
a)}</div>`,i.querySelectorAll(".mathsvg-render[data-svg-key]").forEach(d=>{const u=r.get(d.getAttribute(
"data-svg-key"));u&&d.replaceWith(u)});const c=n.showAll?n.steps.map((d,u)=>mathStepsStepMarkdown(n,
u)).join(`

`):a;try{queueMessageDecorations(i,c)}catch{}}if(n.renderedStep=n.current,n.renderedMarkdown=a,n.renderedShowAll=
!!n.showAll,t&&t.direction&&typeof window.animateMathStepsTransition=="function")try{window.animateMathStepsTransition(
e,t.direction,o)}catch{}typeof window.setActiveMathStepFromRoot=="function"&&window.setActiveMathStepFromRoot(
e)}l(paintMathStepsRoot,"paintMathStepsRoot");function buildMathStepsWaitingHtml(e={}){const t=e.jobId!==
void 0&&e.jobId!==null?String(e.jobId):"";return`<div class="math-steps content-area" role="group" a\
ria-label="\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u89E3\u8AAC" ${['data-math-steps-root="1"','data-mat\
h-steps-waiting="1"','data-current="0"','data-max-reached="0"','data-total="1"','data-show-all="0"',
'data-streaming="1"',t?`data-job-id="${escapeHtml(t)}"`:""].filter(Boolean).join(" ")}><div class="m\
ath-steps-header"><span class="math-steps-counter">\u30B9\u30C6\u30C3\u30D7 1 / 1+</span><span class="math-steps-title">\
\u6E96\u5099\u3057\u3066\u3044\u307E\u3059\u2026</span></div><div class="math-steps-progress" aria-hidden="true"><div class="math-steps-prog\
ress-fill" style="width:20%"></div></div><div class="math-steps-body" data-step-index="0" aria-live=\
"polite"><div class="prose prose-invert text-sm break-words math-steps-prose"><div class="math-steps\
-stream-pending" role="status"><span class="math-steps-stream-pending-dot" aria-hidden="true"></span\
><span>\u30B9\u30C6\u30C3\u30D7 1 \u3092\u7D44\u307F\u7ACB\u3066\u3066\u3044\u307E\u3059\u2026</span></div></div></div><div class="math-steps-actions"><button type="butto\
n" class="math-steps-next" data-math-steps-action="next" disabled aria-disabled="true">\u6B21\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u6E96\u5099\u4E2D\u2026</\
button><div class="math-steps-sub-actions"><button type="button" class="math-steps-prev" data-math-s\
teps-action="prev" disabled aria-disabled="true">\u524D\u3078</button><button type="button" class="math-steps-\
restart" data-math-steps-action="restart" disabled aria-disabled="true">\u6700\u521D\u304B\u3089</button><button type="b\
utton" class="math-steps-why" data-math-steps-action="why" disabled aria-disabled="true"><i class="f\
as fa-circle-question" aria-hidden="true"></i>\u306A\u305C\u304B</button><button type="button" class="math-steps-si\
mplify" data-math-steps-action="simplify" disabled aria-disabled="true"><i class="fas fa-wand-magic-\
sparkles" aria-hidden="true"></i>\u3082\u3063\u3068\u3084\u3055\u3057\u304F</button></div></div><div class="math-steps-status" role="st\
atus" aria-live="polite"></div></div>`}l(buildMathStepsWaitingHtml,"buildMathStepsWaitingHtml");function renderMathStepsInto(e,t,n={}){
if(!e)return!1;const i=n.streaming===!0||!!(n.mathSteps&&n.mathSteps.streaming);let a=String(t||""),
o="";if(i&&typeof window.extractCompletedMathStepsStreamText=="function"){const P=window.extractCompletedMathStepsStreamText(
a);a=P.completedText,o=P.pendingKind}const r=parseMathSteps(a);if(!r.steps.length){if(i){const P=String(
t||"").trim(),I=!!(n.mathSteps&&n.mathSteps.expected),T=/^\s{0,3}#{1,6}\s*(?:ス|ステ|ステッ|ステップ|S|St|Ste|Step)?/i.
test(P),A=P?P.split(`
`).length:0;if(I&&P.length<240&&A<=3||T&&P.length<120&&A<=2)return e.querySelector('.math-steps[data\
-math-steps-waiting="1"]')||(e.innerHTML=buildMathStepsWaitingHtml(n.mathSteps||{})),!0}return!1}const c=e.
querySelector('.math-steps:not([data-math-steps-waiting="1"])'),d=c?getMathStepsRootState(c):null,u=normalizeMathStepsMessageState(
n.state||{}),m=d||{originalSteps:r.steps,expanded:Object.assign({},u.expanded),steps:buildMathStepsDisplaySteps(
r.steps,u.expanded),current:u.current,maxReached:u.max_reached,simplified:Object.assign({},u.simplified),
showOriginal:new Set,showAll:!1,streaming:i};m.originalSteps=r.steps,m.expanded=m.expanded||{},m.steps=
buildMathStepsDisplaySteps(m.originalSteps,m.expanded),m.streaming=i,m.current=clampMathStepsIndex(m.
current,m.steps.length-1),m.maxReached=Math.max(m.maxReached,m.current);const g=i&&o&&m.current===m.
steps.length-1&&!m.showAll,b=g&&typeof window.buildMathStepsPendingPlaceholderHtml=="function"?window.
buildMathStepsPendingPlaceholderHtml(o):"",y=mathStepsStepMarkdown(m,m.current),v=`${y}
__pending__:${g?o:""}`,k=c&&d&&!m.showAll&&!d.renderedShowAll&&d.renderedStep===m.current?d.renderedMarkdown:
null,_=c?c.querySelector(".math-steps-body"):null,C=_?_.querySelectorAll(".math-steps-sec, .math-ste\
ps-plain > *, .math-steps-sec-body > *").length:0,L=!!_&&k!==null&&k===v,F=buildMathStepsHtml(a,{state:{
current:m.current,max_reached:m.maxReached,simplified:m.simplified,expanded:m.expanded},messageId:n.
mathSteps&&n.mathSteps.messageId!==void 0?n.mathSteps.messageId:void 0,jobId:n.mathSteps&&n.mathSteps.
jobId!==void 0?n.mathSteps.jobId:void 0,showAll:!!m.showAll,streaming:m.streaming});if(!F)return!1;e.
innerHTML=F;const B=e.querySelector(".math-steps");if(!B)return!1;mathStepsRootState.set(B,m),mathStepsTextByRoot.
set(B,String(t||"")),m.renderedStep=m.current,m.renderedMarkdown=v;const N=B.querySelector(".math-st\
eps-body");if(L&&_&&N){const P=new Map;_.querySelectorAll(".mathsvg-render[data-svg-key]").forEach(I=>{
const T=I.getAttribute("data-svg-key");T&&!P.has(T)&&P.set(T,I)}),N.querySelectorAll(".mathsvg-rende\
r[data-svg-key]").forEach(I=>{const T=P.get(I.getAttribute("data-svg-key"));T&&I.replaceWith(T)}),N.
replaceWith(_)}else if(N){if(b){const P=N.querySelector(".math-steps-prose");P&&P.insertAdjacentHTML(
"beforeend",b)}i&&!mathStepsReducedMotion()&&N.querySelectorAll(".math-steps-sec, .math-steps-plain \
> *, .math-steps-sec-body > *").forEach((I,T)=>{T>=C&&I.classList.add("math-steps-stream-block-in")});
try{queueMessageDecorations(N,y)}catch{}}return!i&&typeof window.setActiveMathStepFromRoot=="functio\
n"&&window.setActiveMathStepFromRoot(B),!0}l(renderMathStepsInto,"renderMathStepsInto"),window.renderMathStepsInto=
renderMathStepsInto;function navigateMathStepsStep(e,t,n={}){const i=getMathStepsRootState(e);if(!i||
!i.steps.length)return!1;const a=i.current,o=n&&n.relative?a+Number(t||0):Number(t||0);if(o<0||o>i.steps.
length-1)return!1;const r=clampMathStepsIndex(o,i.steps.length-1);if(r===a&&!n.force)return!1;i.current=
r,i.maxReached=Math.max(i.maxReached,r),i.showAll=!1,n&&n.clearOriginal?i.showOriginal.clear():i.showOriginal.
delete(r);const c=n&&n.direction||(r>a?"next":r<a?"prev":"fade"),d=n&&n.statusMessage||(r<a?`\u30B9\u30C6\u30C3\u30D7 ${r+
1} \u306B\u623B\u308A\u307E\u3057\u305F`:`\u30B9\u30C6\u30C3\u30D7 ${r+1} \u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059`);
return mathStepsStatus(e,d),scheduleMathStepsProgress(e),paintMathStepsRoot(e,{direction:c,releaseDx:n&&
n.releaseDx}),n&&n.scrollToBubbleTop&&typeof window.scrollMathStepsBubbleTop=="function"&&window.requestAnimationFrame(
()=>{try{window.scrollMathStepsBubbleTop(e)}catch{}}),!0}l(navigateMathStepsStep,"navigateMathStepsS\
tep"),window.navigateMathStepsStep=navigateMathStepsStep;function handleMathStepsAction(e){const t=e&&
e.target;if(!t||!t.closest)return;const n=t.closest("[data-math-steps-action]");if(!n){const r=t.closest(
".math-steps-all-item[data-step-index]");if(!r||t.closest("button, a, summary, input, textarea, sele\
ct, .mathsvg-render, .mathsvg-repair-bar"))return;try{const m=window.getSelection?window.getSelection():
null;if(m&&String(m.toString()||"").trim())return}catch{}const c=r.closest(".math-steps");if(!c)return;
const d=getMathStepsRootState(c);if(!d||!d.showAll)return;const u=clampMathStepsIndex(r.getAttribute(
"data-step-index"),d.steps.length-1);e.preventDefault(),navigateMathStepsStep(c,u,{relative:!1,force:!0,
direction:"fade",scrollToBubbleTop:!0,statusMessage:`\u30B9\u30C6\u30C3\u30D7 ${u+1} \u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059`,
source:"card_jump"});return}const i=n.closest(".math-steps");if(!i)return;const a=getMathStepsRootState(
i);if(!a)return;const o=n.getAttribute("data-math-steps-action");if(o==="simplify"||o==="why"){if(e.
preventDefault(),n.dataset.longPressHandled==="1"){delete n.dataset.longPressHandled;return}requestMathStepsSimplify(
i,n,{mode:o==="why"?"why":"simplify"});return}if(e.preventDefault(),o==="restore"){if(a.simplifySourceId&&
typeof window.restoreMathStepsSimplifyBranch=="function"){window.restoreMathStepsSimplifyBranch(i,a);
return}const r=a.steps[a.current];if(!r)return;if(r.expanded){const c=a.steps.findIndex(d=>d.sourceIndex===
r.sourceIndex);delete a.expanded[String(r.sourceIndex)],delete a.simplified[String(r.sourceIndex)],a.
steps=buildMathStepsDisplaySteps(a.originalSteps,a.expanded),a.current=clampMathStepsIndex(c>=0?c:0,
a.steps.length-1),a.maxReached=clampMathStepsIndex(a.maxReached,a.steps.length-1),a.showOriginal.delete(
a.current)}else a.showOriginal.add(a.current),delete a.simplified[String(r.sourceIndex)];forgetMathStepsVariants(
i,r.sourceIndex),mathStepsStatus(i,"\u5143\u306E\u8AAC\u660E\u306B\u623B\u3057\u307E\u3057\u305F"),scheduleMathStepsProgress(
i),paintMathStepsRoot(i,{direction:"fade"});return}if(o==="next"){navigateMathStepsStep(i,1,{relative:!0,
scrollToBubbleTop:!0,source:"next"});return}if(o==="prev"){navigateMathStepsStep(i,-1,{relative:!0,scrollToBubbleTop:!0,
source:"prev"});return}if(o==="repair-diagram"){if(e.preventDefault(),e.stopPropagation(),n.dataset.
busy==="1")return;const r=n.closest(".mathsvg-render");if(!r)return;typeof window.requestMathStepsRepairDiagram==
"function"&&window.requestMathStepsRepairDiagram(i,r,n);return}if(o==="toggle-all"){if(a.steps.length<=
1)return;const r=!!a.showAll;a.showAll=!a.showAll;const c=a.current;mathStepsStatus(i,a.showAll?"\u5168\u30B9\u30C6\
\u30C3\u30D7\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059":`\u30B9\u30C6\u30C3\u30D7 ${a.current+
1} \u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059`),paintMathStepsRoot(i,{direction:"fade"}),!r&&a.
showAll&&typeof window.scrollMathStepsAllItem=="function"?window.requestAnimationFrame(()=>{window.requestAnimationFrame(
()=>{try{window.scrollMathStepsAllItem(i,c)}catch{}})}):r&&!a.showAll&&typeof window.scrollMathStepsBubbleTop==
"function"&&window.requestAnimationFrame(()=>{window.requestAnimationFrame(()=>{try{window.scrollMathStepsBubbleTop(
i)}catch{}})});return}if(o==="jump"){const r=clampMathStepsIndex(n.getAttribute("data-step-index"),a.
steps.length-1);navigateMathStepsStep(i,r,{relative:!1,force:!0,direction:"fade",scrollToBubbleTop:!0,
statusMessage:`\u30B9\u30C6\u30C3\u30D7 ${r+1} \u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059`,source:"\
jump"});return}o==="restart"&&navigateMathStepsStep(i,0,{relative:!1,clearOriginal:!0,scrollToBubbleTop:!0,
statusMessage:"\u6700\u521D\u306E\u30B9\u30C6\u30C3\u30D7\u306B\u623B\u308A\u307E\u3057\u305F",source:"\
restart"})}l(handleMathStepsAction,"handleMathStepsAction");function mathStepsChip(){return get("ena\
ble-math-steps")}l(mathStepsChip,"mathStepsChip");function setMathStepsEnabled(e,t={}){const n=!!e&&
mathStepsUiState.master;mathStepsUiState.enabled=n;const i=mathStepsChip();return i&&i.checked!==n&&
(i.checked=n),typeof window.syncMathStepContextBar=="function"&&window.syncMathStepContextBar(),n}l(
setMathStepsEnabled,"setMathStepsEnabled"),window.setMathStepsEnabled=setMathStepsEnabled;function applyMathStepsMaster(e){
mathStepsUiState.master=!!e;const t=get("math-steps-container");t&&t.classList.toggle("hidden",!mathStepsUiState.
master),mathStepsUiState.master||setMathStepsEnabled(!1,{persist:!1})}l(applyMathStepsMaster,"applyM\
athStepsMaster");function applyMathStepsSettings(e){!e||typeof e!="object"||(mathStepsUiState.config=
normalizeMathStepsConfig(Object.prototype.hasOwnProperty.call(e,"math_steps_config")?e.math_steps_config:
mathStepsUiState.config),Object.prototype.hasOwnProperty.call(e,"math_steps_enabled")&&applyMathStepsMaster(
e.math_steps_enabled===!0),mathStepsUiState.loaded=!0)}l(applyMathStepsSettings,"applyMathStepsSetti\
ngs"),window.applyMathStepsSettings=applyMathStepsSettings;function applyMathStepsChatDefaults(e,t){
if(!e||typeof e!="object")return;if(applyMathStepsSettings(e),!mathStepsUiState.master){setMathStepsEnabled(
!1,{persist:!1});return}const n=Object.prototype.hasOwnProperty.call(e,"last_math_steps")?e.last_math_steps:
void 0,i=Object.prototype.hasOwnProperty.call(e,"default_math_steps")?e.default_math_steps:!1;if(t&&
n!==void 0&&n!==null){setMathStepsEnabled(n===!0,{persist:!1});return}setMathStepsEnabled(i===!0,{persist:!1})}
l(applyMathStepsChatDefaults,"applyMathStepsChatDefaults"),window.applyMathStepsChatDefaults=applyMathStepsChatDefaults;
function collectMathStepsSendOption(){return!!(mathStepsUiState.master&&mathStepsUiState.enabled)}l(
collectMathStepsSendOption,"collectMathStepsSendOption"),window.collectMathStepsSendOption=collectMathStepsSendOption;
function openMathStepsModal(){const e=get("math-steps-config-modal");if(!e)return;const t=normalizeMathStepsConfig(
mathStepsUiState.config);get("math-steps-cfg-basics")&&(get("math-steps-cfg-basics").checked=t.basics),
get("math-steps-cfg-level")&&(get("math-steps-cfg-level").value=t.level),get("math-steps-cfg-step-si\
ze")&&(get("math-steps-cfg-step-size").value=t.step_size),get("math-steps-cfg-diagrams")&&(get("math\
-steps-cfg-diagrams").value=t.diagrams),get("math-steps-cfg-animation")&&(get("math-steps-cfg-animat\
ion").checked=t.animation);const n=get("math-steps-config-status");if(n&&(n.textContent=""),typeof showModal==
"function"?showModal("math-steps-config-modal"):e.classList.remove("hidden"),location.pathname!=="/m\
ath-steps")try{history.pushState({modal:"math-steps"},"","/math-steps")}catch{}}l(openMathStepsModal,
"openMathStepsModal"),window.openMathStepsModal=openMathStepsModal;function closeMathStepsModal(e=!1){
const t=get("math-steps-config-modal");if(t&&(typeof hideModal=="function"?hideModal("math-steps-con\
fig-modal"):t.classList.add("hidden")),!e&&location.pathname==="/math-steps")try{history.back()}catch{}}
l(closeMathStepsModal,"closeMathStepsModal"),window.closeMathStepsModal=closeMathStepsModal;async function saveMathStepsConfig(){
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
mathStepsUiState.modalBusy=!1,t&&(t.disabled=!1)}}l(saveMathStepsConfig,"saveMathStepsConfig"),window.
saveMathStepsConfig=saveMathStepsConfig;function buildMathStepsPdfHtml(e,t){const n=parseMathSteps(e);
if(!n.steps.length)return"";const i=normalizeMathStepsMessageState(t);return buildMathStepsDisplaySteps(
n.steps,i.expanded).map(o=>{const r=o.expanded?"":i.simplified[String(o.sourceIndex)],c=o.expanded?o.
body:r&&r.trim()?r:o.body,d=o.problemLabel?`\u3010${pdfEscapeAttr(o.problemLabel)}\u3011 `:"";return`\
<div class="math-steps-pdf-step"><h3 class="math-steps-pdf-heading">\u30B9\u30C6\u30C3\u30D7 ${o.index+
1}${d||o.title?` ${d}${pdfEscapeAttr(o.title)}`:""}</h3><div class="math-steps-pdf-body">${renderMathStepsBodyHtml(
c)}</div>`+(o.expanded||r&&r.trim()?`<div class="math-steps-pdf-note">${o.mode==="why"?"\uFF08\u7406\u7531\u3092\u8FFD\u52A0\uFF09":
"\uFF08\u3084\u3055\u3057\u3044\u8AAC\u660E\uFF09"}</div>`:"")+"</div>"}).join("")}l(buildMathStepsPdfHtml,
"buildMathStepsPdfHtml"),window.buildMathStepsPdfHtml=buildMathStepsPdfHtml;function prepareMathStepsCopyText(e){
const t=String(e||"");if(!t)return t;const n=l(o=>String(o||"").replace(/(`{3,}|~{3,})mathsvg[^\n]*\n[\s\S]*?\n\1[ \t]*(?=\n|$)/gi,
`\uFF3B\u56F3\uFF3D
`).replace(/(`{3,}|~{3,})(?:mathcalc|math[_-]calc)[^\n]*\n([\s\S]*?)\n\1[ \t]*(?=\n|$)/gi,(r,c,d)=>(window.
MathCalc&&typeof window.MathCalc.toPlainText=="function"?window.MathCalc.toPlainText(d):"\uFF3B\u7B46\u7B97\uFF3D")+
`
`),"withoutMathSvg"),i=parseMathSteps(t);if(!i.steps.length)return n(t);const a=[];return i.steps.forEach(
o=>{const r=o.title?` ${o.title}`:"";a.push(`## \u30B9\u30C6\u30C3\u30D7 ${o.index+1}${r}`),a.push(""),
a.push(n(o.body).trim()),a.push("")}),a.join(`
`).replace(/\n{3,}/g,`

`).trim()}l(prepareMathStepsCopyText,"prepareMathStepsCopyText"),window.prepareMathStepsCopyText=prepareMathStepsCopyText;
function initMathSteps(){const e=mathStepsChip();e&&e.addEventListener("change",()=>{const a=!!e.checked;
if(a){const o=[];if(typeof canvasModeEnabled!="undefined"&&canvasModeEnabled){try{syncCanvasModeUi(!1)}catch{}
o.push("Canvas")}if(typeof codingModeEnabled!="undefined"&&codingModeEnabled){try{syncCodingModeUi(!1)}catch{}
o.push("Coding")}o.length&&showToast(`${o.join("\u3068")}\u3092\u30AA\u30D5\u306B\u3057\u307E\u3057\u305F`,
"info",!1)}setMathStepsEnabled(a,{persist:!0})}),["enable-canvas-mode","enable-coding-mode"].forEach(
a=>{const o=get(a);o&&o.addEventListener("change",()=>{!o.checked||!mathStepsUiState.enabled||(setMathStepsEnabled(
!1,{persist:!1}),showToast("\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u3092\u30AA\u30D5\u306B\u3057\u307E\u3057\u305F",
"info",!1))})});let t=null,n=null;const i=l(()=>{n&&(clearTimeout(n),n=null),t=null},"cancelMathStep\
sLongPress");document.addEventListener("pointerdown",a=>{const o=a.target&&a.target.closest?a.target.
closest(".math-steps-simplify, .math-steps-why"):null;!o||o.disabled||o.dataset.busy==="1"||a.pointerType===
"mouse"&&a.button!==0||(i(),delete o.dataset.longPressHandled,t=o,n=setTimeout(()=>{n=null;const r=t;
if(t=null,!r||r.disabled||r.dataset.busy==="1")return;const c=r.closest(".math-steps");if(!c)return;
r.dataset.longPressHandled="1";const d=r.classList.contains("math-steps-why");try{requestMathStepsSimplify(
c,r,{allSteps:!0,mode:d?"why":"simplify"})}catch(u){console.error(u)}},MATH_STEPS_LONG_PRESS_MS))}),
["pointerup","pointercancel","pointerleave"].forEach(a=>{document.addEventListener(a,o=>{t&&(a==="po\
interleave"&&(o.target&&o.target.closest?o.target.closest(".math-steps-simplify, .math-steps-why"):null)!==
t||i())},!0)}),document.addEventListener("contextmenu",a=>{(a.target&&a.target.closest?a.target.closest(
".math-steps-simplify, .math-steps-why"):null)&&a.preventDefault()}),document.addEventListener("clic\
k",a=>{try{handleMathStepsAction(a)}catch(o){console.error(o)}}),ensureUserSettingsSnapshot().then(a=>{
if(!a||(applyMathStepsSettings(a),!mathStepsUiState.master))return;if(!!a.use_last_chat_settings){const r=Object.
prototype.hasOwnProperty.call(a,"last_math_steps")?a.last_math_steps:null;if(r!=null){setMathStepsEnabled(
r===!0,{persist:!1});return}}setMathStepsEnabled(a.default_math_steps===!0,{persist:!1})}).catch(()=>{}),
document.addEventListener("keydown",a=>{var o;a.key==="Escape"&&((o=get("math-steps-config-modal"))!=
null&&o.classList.contains("modal-open"))&&closeMathStepsModal()})}l(initMathSteps,"initMathSteps"),
window.initMathSteps=initMathSteps,document.addEventListener("DOMContentLoaded",()=>{try{initMathSteps()}catch(e){
console.error("math steps init failed",e)}},{once:!0}),l((function(){const t={projects:[],activeProjectUuid:null,
activeProjectName:"",viewingProjectUuid:null,viewingProjectDetail:null,editingProjectUuid:null,movingThreadId:null,
projectThreadsPage:1,projectThreadsHasNext:!1,projectThreadsQuery:"",projectThreadsReqSeq:0,projectViewHideTimer:null,
searchTimer:null},n=l(T=>document.getElementById(T),"byId");function i(T,A){return String(T||"").replace(
"/0","/"+encodeURIComponent(String(A||"")))}l(i,"projectUrl");function a(T,A){return(window.CHAT_CONFIG&&
window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.handleProjectFileItem||"/api/projects/0/files/0").replace(
"/projects/0/","/projects/"+encodeURIComponent(String(T||""))+"/").replace(/\/files\/0$/,"/files/"+encodeURIComponent(
String(A||"")))}l(a,"projectFileItemUrl");function o(T){const A=Number(T||0);return A<1024?`${A} B`:
A<1024*1024?`${(A/1024).toFixed(1)} KB`:`${(A/(1024*1024)).toFixed(1)} MB`}l(o,"formatBytes");function r(T){
return typeof escapeHtml=="function"?escapeHtml(T==null?"":String(T)):String(T==null?"":T).replace(/&/g,
"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}l(r,
"esc");function c(){const T=[];try{typeof MODELS!="undefined"&&Array.isArray(MODELS)&&MODELS.forEach(
A=>{(A.items||[]).forEach(O=>{const D=String(O.id||""),H=D.toLowerCase();D&&(/(image|video|tts|audio|live|embedding|ocr|transcribe|lyria|veo|sora|ideogram|dall-e|imagen|search)/.
test(H)||(H.startsWith("gemini-")||H.startsWith("gpt-")||H.startsWith("o1-")||H.startsWith("o3-")||H.
startsWith("claude-")||H.startsWith("grok-")||H.startsWith("glm-"))&&T.push({id:D,name:O.name||D,group:A.
group||""}))})})}catch{}return T}l(c,"listVisionCapableModels");function d(T,A,O){if(!T)return;const D=String(
A||"").trim(),H=O?`\u30E6\u30FC\u30B6\u30FC\u8A2D\u5B9A\u306E\u65E2\u5B9A\u5024\u3092\u4F7F\u3046 (${O}\
)`:"\u30E6\u30FC\u30B6\u30FC\u8A2D\u5B9A\u306E\u65E2\u5B9A\u5024\u3092\u4F7F\u3046",R=c();let G=`<op\
tion value="">${r(H)}</option>`,V=!D;R.forEach(W=>{W.id===D&&(V=!0),G+=`<option value="${r(W.id)}">${r(
W.name)}</option>`}),D&&!V&&(G+=`<option value="${r(D)}">${r(D)}</option>`),T.innerHTML=G,T.value=D}
l(d,"populateVisionModelSelect");function u(){try{const T=n("set-default-vision-model");if(T&&T.value)
return T.value;if(typeof currentVisionModel=="string"&&currentVisionModel)return currentVisionModel}catch{}
return"gemini-3-flash-preview"}l(u,"getDefaultVisionModelFromSettings");function m(){const T=n("proj\
ect-chat-banner"),A=n("project-chat-banner-name"),O=n("project-chat-banner-meta");if(!T)return;const D=n(
"project-view"),H=!!(D&&!D.classList.contains("hidden"));if(!t.activeProjectUuid||H){T.classList.add(
"hidden");return}const R=t.projects.find(V=>V.uuid===t.activeProjectUuid),G=t.activeProjectName||R&&
R.name||"Project";if(A&&(A.textContent=G),O){const V=R?Number(R.file_count||0):0;O.textContent=V>0?`\
\u5171\u6709\u30D5\u30A1\u30A4\u30EB ${V}\u4EF6`:""}T.classList.remove("hidden")}l(m,"updateProjectC\
hatBanner");function g(){const T=n("project-list");if(T){if(!t.projects.length){T.innerHTML='<div cl\
ass="px-2 py-1 text-[11px] text-gray-500">\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306A\u3057</div>';return}
T.innerHTML="",t.projects.forEach(A=>{const O=t.viewingProjectUuid===A.uuid||t.activeProjectUuid===A.
uuid,D=document.createElement("div");D.className=`px-2 py-1.5 rounded hover:bg-gray-700 cursor-point\
er text-xs text-gray-300 flex items-center justify-between gap-1 group ${O?"bg-gray-700/60 border-l-\
2 border-amber-400":""}`,D.dataset.projectUuid=A.uuid;const H=Number(A.thread_count||0);D.innerHTML=
`
                        <div class="flex items-center gap-1.5 min-w-0 flex-1">
                            <i class="fas fa-folder text-amber-300/90 text-[11px] shrink-0"></i>
                            <span class="truncate">${r(A.name)}</span>
                        </div>
                        <div class="flex items-center gap-1 shrink-0">
                            <span class="text-[10px] text-gray-500">${H}</span>
                            <button type="button" class="text-gray-500 hover:text-white px-1 opacity\
-100 md:opacity-0 md:group-hover:opacity-100 transition" data-project-edit="${r(A.uuid)}" title="\u30D7\u30ED\u30B8\
\u30A7\u30AF\u30C8\u3092\u7DE8\u96C6">
                                <i class="fas fa-pen text-[10px]"></i>
                            </button>
                        </div>
                    `,D.onclick=R=>{if(R.target&&R.target.closest?R.target.closest("[data-project-ed\
it]"):null){R.stopPropagation(),window.openProjectModal(A.uuid);return}window.openProjectView(A.uuid)},
T.appendChild(D)})}}l(g,"renderSidebarProjects");async function b(){try{const T=window.CHAT_CONFIG&&
window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.handleProjects||"/api/projects",A=await apiFetch(T);
if(!A.ok)return t.projects;const O=await A.json();Array.isArray(O)&&(t.projects=O,g(),m())}catch(T){
console.error("Failed to load projects:",T)}return t.projects}l(b,"loadProjects");function y(T){const A=n(
"project-view-file-list"),O=n("project-view-file-count");if(!A)return;const D=T&&Array.isArray(T.files)?
T.files:[];if(O&&(O.textContent=`(${D.length})`),!D.length){A.innerHTML='<div class="text-xs text-gr\
ay-500 py-3 text-center">\u5171\u6709\u30D5\u30A1\u30A4\u30EB\u306F\u307E\u3060\u3042\u308A\u307E\u305B\u3093\u3002\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u307E\u305F\u306F\u30E9\u30A4\u30D6\u30E9\u30EA\u304B\u3089\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002</div>';
return}A.innerHTML="",D.forEach(H=>{const R=document.createElement("div");R.className="flex items-ce\
nter justify-between gap-2 rounded-lg border border-gray-700/70 bg-gray-900/70 px-2.5 py-2 text-xs";
const G=H.is_image?"fa-image text-purple-300":"fa-file-lines text-blue-300",V=H.note?`<div class="te\
xt-[10px] text-gray-400 truncate">${r(H.note)}</div>`:"";R.innerHTML=`
                        <div class="flex items-center gap-2 min-w-0 flex-1">
                            <i class="fas ${G} shrink-0"></i>
                            <div class="min-w-0 flex-1">
                                <div class="text-gray-200 truncate" title="${r(H.filename)}">${r(H.filename)}\
</div>
                                ${V}
                                <div class="text-[10px] text-gray-500">${r(o(H.size))}${H.is_image?"\
 \xB7 \u753B\u50CF":""}</div>
                            </div>
                        </div>
                        <div class="flex items-center gap-1 shrink-0">
                            <button type="button" class="text-gray-400 hover:text-blue-300 p-1" data\
-pf-note="${H.id}" title="\u30E1\u30E2\u3092\u7DE8\u96C6"><i class="fas fa-note-sticky text-[11px]"></i></button>
                            <button type="button" class="text-gray-400 hover:text-red-400 p-1" data-\
pf-remove="${H.id}" title="\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u304B\u3089\u5916\u3059"><i class="fas fa-times text-[11px]"></i></button>
                        </div>
                    `,R.onclick=async W=>{if(W.target&&W.target.closest?W.target.closest("[data-pf-n\
ote]"):null){W.stopPropagation();const Q=prompt("\u3053\u306E\u30D5\u30A1\u30A4\u30EB\u306E\u77ED\u3044\u8AAC\u660E\u30FB\u30E1\u30E2\uFF08\u30E2\u30C7\u30EB\u304C\u53C2\u7167\u5224\u65AD\u306B\u4F7F\u3044\u307E\u3059\uFF09:",
H.note||"");if(Q===null)return;try{(await apiFetch(a(T.uuid,H.id),{method:"PUT",headers:{"Content-Ty\
pe":"application/json"},body:JSON.stringify({note:Q})})).ok?(await F(),showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u30E1\u30E2\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F",
"success")):showToast("\u30E1\u30E2\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}catch{showToast("\u30E1\u30E2\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}return}if(W.target&&W.target.closest?W.target.closest("[data-pf-remove]"):null){if(W.stopPropagation(),
!confirm(`\u300C${H.filename}\u300D\u3092\u3053\u306E\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u304B\u3089\u5916\u3057\u307E\u3059\u304B\uFF1F
\uFF08\u30D5\u30A1\u30A4\u30EB\u30E9\u30A4\u30D6\u30E9\u30EA\u306E\u5B9F\u4F53\u306F\u6B8B\u308A\u307E\u3059\uFF09`))
return;try{(await apiFetch(a(T.uuid,H.id),{method:"DELETE"})).ok?(await F(),await b(),showToast("\u30D7\u30ED\u30B8\
\u30A7\u30AF\u30C8\u304B\u3089\u30D5\u30A1\u30A4\u30EB\u3092\u5916\u3057\u307E\u3057\u305F","success")):
showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}catch{showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}},A.appendChild(R)})}l(y,"renderProjectFiles");function v(T){const A=n("project-view-vi\
sion-toggle"),O=n("project-view-vision-model-wrap"),D=n("project-view-vision-model-select"),H=n("pro\
ject-view-vision-hint");if(!A)return;const R=!!(T&&T.use_vision_for_images);A.checked=R,O&&O.classList.
toggle("hidden",!R),D&&d(D,T?T.vision_model:"",u()),H&&(H.textContent=R?`ON: \u5171\u6709\u753B\u50CF\u304C\u53C2\u7167\u3055\u308C\u305F\u3068\u304D ${T.
effective_vision_model||u()} \u3067\u30C6\u30AD\u30B9\u30C8\u89E3\u6790\u3057\u307E\u3059\u3002`:"OF\
F\u306E\u3068\u304D\u306F\u5171\u6709\u753B\u50CF\u306E\u4E2D\u8EAB\u3092\u8AAD\u307E\u305A\u3001\u30E1\u30BF\u60C5\u5831\u3068\u6848\u5185\u306E\u307F\u8FD4\u3057\u307E\u3059\u3002")}
l(v,"renderProjectVisionBar");function k(T,A=5){if(!T)return;const O=["62%","48%","74%","55%","68%"];
let D='<div class="space-y-1.5" aria-busy="true" aria-label="\u30C1\u30E3\u30C3\u30C8\u4E00\u89A7\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D">';
for(let H=0;H<A;H++){const R=O[H%O.length];D+=`<div class="project-thread-skeleton-row"><div class="\
project-thread-skeleton-left"><div class="project-thread-skeleton-star project-thread-skeleton-shimm\
er"></div><div class="project-thread-skeleton-title project-thread-skeleton-shimmer" style="width:${R}\
"></div></div><div class="project-thread-skeleton-actions"><div class="project-thread-skeleton-dot p\
roject-thread-skeleton-shimmer"></div><div class="project-thread-skeleton-dot project-thread-skeleto\
n-shimmer"></div></div></div>`}D+="</div>",T.innerHTML=D}l(k,"renderProjectThreadsSkeleton");function _(){
const T=n("project-view");if(T){if(t.projectViewHideTimer&&(clearTimeout(t.projectViewHideTimer),t.projectViewHideTimer=
null),T.classList.remove("project-view-enter","project-view-leave"),typeof window.showModal=="functi\
on"){window.showModal("project-view");return}T.classList.remove("hidden"),T.style.display="flex"}}l(
_,"showProjectViewAnimated");function C(){const T=n("project-view");if(!(!T||T.classList.contains("h\
idden"))){if(t.projectViewHideTimer&&(clearTimeout(t.projectViewHideTimer),t.projectViewHideTimer=null),
T.classList.remove("project-view-enter","project-view-leave"),typeof window.hideModal=="function"){window.
hideModal("project-view");return}T.classList.add("hidden"),T.style.display="none"}}l(C,"hideProjectV\
iewAnimated");async function L(T,A=!1){var V,W;const O=n("project-view-thread-list"),D=n("project-vi\
ew-thread-more-btn");if(!O||!T)return;const H=++t.projectThreadsReqSeq;A||(t.projectThreadsPage=1,t.
projectThreadsHasNext=!1,D&&D.classList.add("hidden"),k(O,5));const G=`${i(((W=(V=window.CHAT_CONFIG)==
null?void 0:V.urls)==null?void 0:W.handleProjectThreads)||"/api/projects/0/threads",T)}?q=${encodeURIComponent(
t.projectThreadsQuery||"")}&page=${t.projectThreadsPage}`;try{const X=await apiFetch(G);if(H!==t.projectThreadsReqSeq)
return;if(!X.ok){A||(O.innerHTML='<div class="text-xs text-red-400 py-4 text-center">\u30C1\u30E3\u30C3\u30C8\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\
\u305F\u3002</div>');return}const ae=await X.json();if(H!==t.projectThreadsReqSeq)return;const Q=Array.
isArray(ae.threads)?ae.threads:[];A||(O.innerHTML=""),!A&&!Q.length?O.innerHTML='<div class="text-xs\
 text-gray-500 py-4 text-center">\u3053\u306E\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306B\u306F\u307E\u3060\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002\u300C\u65B0\u898F\u30C1\u30E3\u30C3\u30C8\u300D\u307E\u305F\u306F\u300C\u65E2\u5B58\u30C1\u30E3\u30C3\u30C8\u3092\u8FFD\u52A0\u300D\u304B\u3089\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002</div>':
Q.forEach(se=>{const ce=String(se.id),ke=document.createElement("div"),me=se.is_bookmarked?"text-yel\
low-400":"text-gray-500",ue=se.is_temporary?'<span class="text-[9px] text-amber-300 border border-am\
ber-500/50 rounded px-1">\u4E00\u6642</span>':"";ke.className="p-2 rounded-lg hover:bg-gray-700/70 c\
ursor-pointer text-xs text-gray-200 flex items-center justify-between gap-2 group border border-tran\
sparent hover:border-gray-700",ke.innerHTML=`
                                <div class="flex items-center gap-1.5 min-w-0 flex-1">
                                    <button type="button" class="${me} hover:text-yellow-400 px-1" d\
ata-pt-star="${r(ce)}"><i class="fas fa-star text-[10px]"></i></button>
                                    <span class="truncate">${r(se.title||"New Chat")}</span>
                                    ${ue}
                                </div>
                                <div class="flex items-center gap-1 shrink-0 opacity-100 md:opacity-\
0 md:group-hover:opacity-100 transition">
                                    <button type="button" class="text-gray-400 hover:text-amber-300 \
px-1" data-pt-move="${r(ce)}" title="\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u79FB\u52D5\u30FB\u89E3\u9664"><i class="fas fa-folder-open text-[11px]"></i></bu\
tton>
                                    <button type="button" class="text-gray-400 hover:text-white px-1\
" data-pt-rename="${r(ce)}" title="\u540D\u524D\u5909\u66F4"><i class="fas fa-pen text-[11px]"></i></button>
                                    <button type="button" class="text-gray-400 hover:text-red-400 px\
-1" data-pt-delete="${r(ce)}" title="\u524A\u9664"><i class="fas fa-trash text-[11px]"></i></button>
                                </div>
                            `,ke.onclick=async le=>{var Be,Ie,Ve,re,ve,Oe,Ge,ge;if((Ie=(Be=le.target)==
null?void 0:Be.closest)==null?void 0:Ie.call(Be,"[data-pt-star]")){le.stopPropagation(),typeof toggleBookmark==
"function"&&await toggleBookmark(le,ce),await L(T,!1);return}if((re=(Ve=le.target)==null?void 0:Ve.closest)==
null?void 0:re.call(Ve,"[data-pt-move]")){le.stopPropagation(),window.openMoveThreadProjectModal(le,
ce,se.title||"New Chat",T);return}if((Oe=(ve=le.target)==null?void 0:ve.closest)==null?void 0:Oe.call(
ve,"[data-pt-rename]")){le.stopPropagation(),typeof renameThread=="function"&&await renameThread(le,
ce),setTimeout(()=>L(T,!1),300);return}if((ge=(Ge=le.target)==null?void 0:Ge.closest)==null?void 0:ge.
call(Ge,"[data-pt-delete]")){le.stopPropagation(),typeof deleteThread=="function"&&await deleteThread(
le,ce),setTimeout(()=>{L(T,!1),b()},300);return}window.hideProjectViewForChat(),typeof loadMessages==
"function"&&loadMessages(ce)},O.appendChild(ke)}),t.projectThreadsHasNext=!!ae.has_next,t.projectThreadsHasNext&&
t.projectThreadsPage++,D&&D.classList.toggle("hidden",!t.projectThreadsHasNext)}catch(X){console.error(
"Failed to load project threads:",X)}}l(L,"loadProjectThreads");async function F(){var R,G;if(!t.viewingProjectUuid)
return null;const T=i(((G=(R=window.CHAT_CONFIG)==null?void 0:R.urls)==null?void 0:G.handleProjectItem)||
"/api/projects/0",t.viewingProjectUuid),A=await apiFetch(T);if(!A.ok)return null;const O=await A.json();
t.viewingProjectDetail=O,t.activeProjectUuid=O.uuid,t.activeProjectName=O.name,n("project-view-name")&&
(n("project-view-name").textContent=O.name||"");const D=n("project-view-desc");D&&(D.textContent=O.description||
"",D.classList.toggle("hidden",!O.description));const H=n("project-view-instruction-preview");return H&&
(H.textContent=O.instruction&&String(O.instruction).trim()?O.instruction:"\uFF08\u672A\u8A2D\u5B9A\uFF09"),
v(O),y(O),O}l(F,"refreshViewingProject"),window.openProjectView=async(T,A={})=>{if(!T)return;t.viewingProjectUuid=
String(T),t.activeProjectUuid=String(T);const O=t.projects.find(D=>D.uuid===t.viewingProjectUuid);if(O&&
(t.activeProjectName=O.name,n("project-view-name")&&(n("project-view-name").textContent=O.name||"")),
_(),n("welcome-screen")&&n("welcome-screen").classList.add("hidden"),m(),g(),!A.skipHistory){const D="\
/p/"+encodeURIComponent(t.viewingProjectUuid);location.pathname!==D&&history.pushState({projectUuid:t.
viewingProjectUuid},"",D)}if(window.innerWidth<768&&n("overlay"))try{n("overlay").click()}catch{}t.projectThreadsQuery=
"",n("project-view-thread-search")&&(n("project-view-thread-search").value=""),await Promise.all([F(),
L(t.viewingProjectUuid,!1)])},window.refreshViewingProjectThreads=()=>{t.viewingProjectUuid&&L(t.viewingProjectUuid,
!1)},window.isProjectViewOpen=()=>{const T=n("project-view");return!!(t.viewingProjectUuid||T&&!T.classList.
contains("hidden"))},window.hideProjectViewForChat=()=>{C(),t.viewingProjectUuid=null,m(),g()},window.
closeProjectView=(T={})=>{C(),t.viewingProjectUuid=null,t.viewingProjectDetail=null,T.keepContext||(t.
activeProjectUuid=null,t.activeProjectName=""),m(),g(),!T.skipHistory&&location.pathname.startsWith(
"/p/")&&history.pushState({},"","/"),!T.keepWelcome&&!currentThreadId&&n("welcome-screen")&&n("welco\
me-screen").classList.remove("hidden")},window.setActiveProjectContext=(T,A)=>{t.activeProjectUuid=T?
String(T):null,t.activeProjectName=A?String(A):"",m(),g()},window.getActiveProjectId=()=>t.activeProjectUuid||
null,window.openProjectModal=async(T=null)=>{var ae,Q;t.editingProjectUuid=T?String(T):null;const A=n(
"project-modal-title"),O=n("project-name-input"),D=n("project-desc-input"),H=n("project-inst-input"),
R=n("project-use-vision-toggle"),G=n("project-vision-model-wrap"),V=n("project-vision-model-select");
let W=null;if(t.editingProjectUuid&&(W=t.viewingProjectDetail&&t.viewingProjectDetail.uuid===t.editingProjectUuid?
t.viewingProjectDetail:t.projects.find(se=>se.uuid===t.editingProjectUuid),!W))try{const se=await apiFetch(
i(((Q=(ae=window.CHAT_CONFIG)==null?void 0:ae.urls)==null?void 0:Q.handleProjectItem)||"/api/project\
s/0",t.editingProjectUuid));se.ok&&(W=await se.json())}catch{}A&&(A.textContent=W?"Edit Project":"Cr\
eate New Project"),O&&(O.value=W&&W.name||""),D&&(D.value=W&&W.description||""),H&&(H.value=W&&W.instruction||
"");const X=!!(W&&W.use_vision_for_images);R&&(R.checked=X),G&&G.classList.toggle("hidden",!X),V&&d(
V,W?W.vision_model:"",u()),showModal("project-modal"),O&&setTimeout(()=>O.focus(),50)},window.closeProjectModal=
(T=!1)=>{hideModal("project-modal"),t.editingProjectUuid=null,!T&&location.pathname==="/project"&&history.
back()},window.openMoveThreadProjectModal=async(T,A,O,D=null)=>{T&&typeof T.stopPropagation=="functi\
on"&&T.stopPropagation(),t.movingThreadId=String(A||""),t.projects.length||await b();const H=n("move\
-thread-project-chat-name");H&&(H.textContent=O||"\u30C1\u30E3\u30C3\u30C8");const R=n("move-thread-\
project-select");if(R){let G='<option value="">\uFF08\u672A\u6240\u5C5E / \u901A\u5E38\u306E\u5C65\u6B74\u3078\u623B\u3059\uFF09</option>';
t.projects.forEach(V=>{G+=`<option value="${r(V.uuid)}">${r(V.name)}</option>`}),R.innerHTML=G,R.value=
D?String(D):""}showModal("move-thread-project-modal")},window.closeMoveThreadProjectModal=()=>{hideModal(
"move-thread-project-modal"),t.movingThreadId=null},window.syncThreadProjectSettingsModal=T=>{const A=n(
"thread-project-select"),O=n("thread-project-instruction-controls"),D=n("thread-include-project-inst\
ruction"),H=n("thread-project-instruction-preview"),R=n("thread-open-project-btn");if(!A)return;let G='\
<option value="">\uFF08\u672A\u6240\u5C5E\uFF09</option>';t.projects.forEach(X=>{G+=`<option value="${r(
X.uuid)}">${r(X.name)}</option>`});const V=T&&T.project_id?String(T.project_id):"";V&&!t.projects.some(
X=>X.uuid===V)&&(G+=`<option value="${r(V)}">${r(T.project_name||V)}</option>`),A.innerHTML=G,A.value=
V,D&&(D.checked=T?T.include_project_instruction!==!1:!0);const W=l(()=>{const X=A.value||"";if(O&&O.
classList.toggle("hidden",!X),H)if(X&&T&&X===String(T.project_id||""))H.value=T.project_instruction||
"";else if(X){const ae=t.projects.find(Q=>Q.uuid===X);H.value=ae&&ae.instruction||""}else H.value="";
R&&(R.onclick=()=>{A.value&&(typeof window.closeThreadModal=="function"&&window.closeThreadModal(!0),
window.openProjectView(A.value))})},"updateControls");A.onchange=W,W()};async function B(){var H,R;if(!t.
viewingProjectUuid)return;const T=n("project-view-vision-toggle"),A=n("project-view-vision-model-sel\
ect"),O=!!(T&&T.checked),D=A&&A.value||"";try{const G=i(((R=(H=window.CHAT_CONFIG)==null?void 0:H.urls)==
null?void 0:R.handleProjectItem)||"/api/projects/0",t.viewingProjectUuid),V=await apiFetch(G,{method:"\
PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({use_vision_for_images:O,vision_model:D})});
if(V.ok){const W=await V.json();t.viewingProjectDetail=W,v(W),await b(),showToast("\u753B\u50CF\u306EVision\u30E2\u30C7\u30EB\u8A2D\u5B9A\u3092\u4FDD\u5B58\
\u3057\u307E\u3057\u305F","success")}else showToast("Vision\u30E2\u30C7\u30EB\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch{showToast("Vision\u30E2\u30C7\u30EB\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}l(B,"saveProjectVisionInline");async function N(T){var O,D;if(!t.viewingProjectUuid||!Array.
isArray(T)||!T.length)return;const A=i(((D=(O=window.CHAT_CONFIG)==null?void 0:O.urls)==null?void 0:
D.handleProjectFiles)||"/api/projects/0/files",t.viewingProjectUuid);try{const H=await apiFetch(A,{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({filepaths:T})}),R=await H.json().
catch(()=>({}));if(!H.ok){showToast(R.error==="project_file_limit_exceeded"?"\u5171\u6709\u30D5\u30A1\u30A4\u30EB\u306E\u4E0A\u9650\uFF0850\u4EF6\uFF09\u306B\u9054\u3057\u3066\u3044\u307E\u3059":
"\u30D5\u30A1\u30A4\u30EB\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const G=Array.isArray(R.added)?R.added.length:0;await F(),await b(),G>0?showToast(`\u5171\u6709\u30D5\u30A1\u30A4\u30EB\u3092 ${G}\
 \u4EF6\u8FFD\u52A0\u3057\u307E\u3057\u305F`,"success"):showToast("\u9078\u629E\u3057\u305F\u30D5\u30A1\u30A4\u30EB\u306F\u65E2\u306B\u8FFD\u52A0\u6E08\u307F\u3067\u3059",
"info")}catch{showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}l(N,"attachFilepathsToViewingProject");async function P(T){if(!t.viewingProjectUuid||!T||
!T.length)return;const A=window.CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.upload||
"/upload",O=[];for(const D of Array.from(T)){const H=new FormData;H.append("file",D);try{const R=await apiFetch(
A,{method:"POST",body:H}),G=await R.json().catch(()=>({})),V=G.filepath||G.path||G.url;R.ok&&V?O.push(
V):showToast(`\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u5931\u6557: ${D.name}`,"error",!0)}catch{showToast(
`\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u5931\u6557: ${D.name}`,"error",!0)}}O.length&&await N(O)}l(P,
"uploadFilesForViewingProject");function I(){n("add-project-btn")&&(n("add-project-btn").onclick=()=>window.
openProjectModal(null)),n("project-use-vision-toggle")&&(n("project-use-vision-toggle").onchange=()=>{
const T=n("project-vision-model-wrap");T&&T.classList.toggle("hidden",!n("project-use-vision-toggle").
checked)}),n("save-project-btn")&&(n("save-project-btn").onclick=async()=>{var V,W,X,ae,Q,se,ce,ke,me;
const T=(((V=n("project-name-input"))==null?void 0:V.value)||"").trim(),A=(((W=n("project-desc-input"))==
null?void 0:W.value)||"").trim(),O=((X=n("project-inst-input"))==null?void 0:X.value)||"",D=!!((ae=n(
"project-use-vision-toggle"))!=null&&ae.checked),H=((Q=n("project-vision-model-select"))==null?void 0:
Q.value)||"";if(!T){showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const R=!!t.editingProjectUuid,G=R?i(((ce=(se=window.CHAT_CONFIG)==null?void 0:se.
urls)==null?void 0:ce.handleProjectItem)||"/api/projects/0",t.editingProjectUuid):((me=(ke=window.CHAT_CONFIG)==
null?void 0:ke.urls)==null?void 0:me.handleProjects)||"/api/projects";try{const ue=await apiFetch(G,
{method:R?"PUT":"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:T,description:A,
instruction:O,use_vision_for_images:D,vision_model:H})}),le=await ue.json().catch(()=>({}));if(!ue.ok){
showToast(le.error==="name_taken"?"\u540C\u3058\u540D\u524D\u306E\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u304C\u65E2\u306B\u3042\u308A\u307E\u3059":
"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","\
error",!0);return}window.closeProjectModal(!0),await b(),R&&t.viewingProjectUuid===le.uuid?await F():
!R&&le.uuid&&await window.openProjectView(le.uuid),showToast(R?"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F":
"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u4F5C\u6210\u3057\u307E\u3057\u305F","success")}catch{showToast(
"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","\
error",!0)}}),n("save-move-thread-project-btn")&&(n("save-move-thread-project-btn").onclick=async()=>{
var A;if(!t.movingThreadId)return;const T=((A=n("move-thread-project-select"))==null?void 0:A.value)||
null;try{const O=await apiFetch(`/api/threads/${encodeURIComponent(t.movingThreadId)}/settings`,{method:"\
PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({project_id:T})});if(!O.ok){showToast(
"\u30C1\u30E3\u30C3\u30C8\u306E\u79FB\u52D5\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const D=await O.json().catch(()=>({}));String(currentThreadId||"")===t.movingThreadId&&window.setActiveProjectContext(
D.project_id||null,D.project_name||""),window.closeMoveThreadProjectModal(),await b(),typeof loadThreads==
"function"&&loadThreads(),t.viewingProjectUuid&&await L(t.viewingProjectUuid,!1),showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u6240\u5C5E\u30D7\
\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F","success")}catch{showToast(
"\u30C1\u30E3\u30C3\u30C8\u306E\u79FB\u52D5\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}),
n("project-chat-banner-open")&&(n("project-chat-banner-open").onclick=()=>{t.activeProjectUuid&&window.
openProjectView(t.activeProjectUuid)}),n("project-view")&&n("project-view").addEventListener("click",
T=>{T.target===n("project-view")&&window.closeProjectView()}),n("project-view-back-btn")&&(n("projec\
t-view-back-btn").onclick=()=>{window.closeProjectView()}),n("project-view-new-chat-btn")&&(n("proje\
ct-view-new-chat-btn").onclick=()=>{const T=t.viewingProjectUuid,A=t.viewingProjectDetail&&t.viewingProjectDetail.
name||t.activeProjectName;window.hideProjectViewForChat(),typeof startNewChat=="function"&&startNewChat(
{preserveProject:!0,projectId:T,projectName:A}),window.setActiveProjectContext(T,A);const O=n("promp\
t-input");O&&O.focus()}),n("project-view-edit-btn")&&(n("project-view-edit-btn").onclick=()=>{t.viewingProjectUuid&&
window.openProjectModal(t.viewingProjectUuid)}),n("project-view-edit-inst-btn")&&(n("project-view-ed\
it-inst-btn").onclick=()=>{t.viewingProjectUuid&&window.openProjectModal(t.viewingProjectUuid)}),n("\
project-view-delete-btn")&&(n("project-view-delete-btn").onclick=async()=>{var A,O;const T=t.viewingProjectDetail;
if(T&&confirm(`\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u300C${T.name}\u300D\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u6240\u5C5E\u3057\u3066\u3044\u305F\u30C1\u30E3\u30C3\u30C8\u306F\u524A\u9664\u3055\u308C\u305A\u3001\u901A\u5E38\u306E\u5C65\u6B74\uFF08\u672A\u6240\u5C5E\uFF09\u3078\u623B\u308A\u307E\u3059\u3002`))
try{const D=i(((O=(A=window.CHAT_CONFIG)==null?void 0:A.urls)==null?void 0:O.handleProjectItem)||"/a\
pi/projects/0",T.uuid);if(!(await apiFetch(D,{method:"DELETE"})).ok){showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}window.closeProjectView(),await b(),typeof loadThreads=="function"&&loadThreads(),
showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u524A\u9664\u3057\u307E\u3057\u305F\uFF08\u6240\u5C5E\u30C1\u30E3\u30C3\u30C8\u306F\u672A\u6240\u5C5E\u3078\u79FB\u52D5\u3057\u307E\u3057\u305F\uFF09",
"success")}catch{showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}),n("project-view-vision-toggle")&&(n("project-view-vision-toggle").onchange=()=>{const T=n(
"project-view-vision-model-wrap");T&&T.classList.toggle("hidden",!n("project-view-vision-toggle").checked),
B()}),n("project-view-vision-model-select")&&(n("project-view-vision-model-select").onchange=()=>B()),
n("project-view-upload-file-btn")&&n("project-view-file-input")&&(n("project-view-upload-file-btn").
onclick=()=>{const T=n("project-view-file-input");T&&(T.value="",T.click())},n("project-view-file-in\
put").onchange=T=>{const A=T.target&&T.target.files;A&&A.length&&P(A)}),n("project-view-lib-file-btn")&&
(n("project-view-lib-file-btn").onclick=()=>{t.viewingProjectUuid&&(window.__libProjectAttachCallback=
async T=>{window.__libProjectAttachCallback=null,typeof window.closeLibModal=="function"&&window.closeLibModal(
!0),await N(T)},typeof openLibModal=="function"&&openLibModal(!0))}),n("project-view-thread-search")&&
(n("project-view-thread-search").oninput=T=>{t.projectThreadsQuery=(T.target&&T.target.value||"").trim(),
t.searchTimer&&clearTimeout(t.searchTimer),t.searchTimer=setTimeout(()=>{t.viewingProjectUuid&&L(t.viewingProjectUuid,
!1)},250)}),n("project-view-thread-more-btn")&&(n("project-view-thread-more-btn").onclick=()=>{t.viewingProjectUuid&&
t.projectThreadsHasNext&&L(t.viewingProjectUuid,!0)})}l(I,"bindProjectsUi"),window.loadProjects=b,window.
getViewingProjectId=()=>t.viewingProjectUuid||null,window.getViewingProjectDetail=()=>t.viewingProjectDetail||
null,window.getActiveProjectName=()=>t.activeProjectName||"",window.loadProjectThreads=L,window.refreshViewingProjectIfOpen=
()=>{t.viewingProjectUuid&&(F(),L(t.viewingProjectUuid,!1))},document.addEventListener("DOMContentLo\
aded",()=>{try{I(),b().then(()=>{const T=window.CHAT_CONFIG&&window.CHAT_CONFIG.initialProjectId;T&&
window.openProjectView(T,{skipHistory:!0})})}catch(T){console.error("projects init failed",T)}},{once:!0})}),
"initProjectsModule")(),l((function(){const t={addChatItems:[],addChatSelectedIds:new Set,addChatSelectedTitles:new Map,
addChatPage:1,addChatHasNext:!1,addChatQuery:"",addChatSearchTimer:null,addChatLoading:!1,addChatSubmitting:!1,
addChatReqSeq:0};function n(c){if(!c)return{key:"unknown",label:"\u65E5\u4ED8\u4E0D\u660E",timeText:""};
const d=new Date(c);if(Number.isNaN(d.getTime()))return{key:"unknown",label:"\u65E5\u4ED8\u4E0D\u660E",
timeText:""};const u=d.getFullYear(),m=d.getMonth()+1,g=d.getDate(),b=l(B=>String(B).padStart(2,"0"),
"pad"),y=`${u}-${b(m)}-${b(g)}`,v=`${b(d.getHours())}:${b(d.getMinutes())}`,k=new Date,_=new Date(k.
getFullYear(),k.getMonth(),k.getDate()),C=Math.round((_.getTime()-new Date(u,d.getMonth(),g).getTime())/
864e5),L=["\u65E5","\u6708","\u706B","\u6C34","\u6728","\u91D1","\u571F"][d.getDay()]||"";let F=`${u}\
\u5E74${m}\u6708${g}\u65E5 (${L})`;return C===0?F=`\u4ECA\u65E5 (${u}/${b(m)}/${b(g)})`:C===1&&(F=`\u6628\
\u65E5 (${u}/${b(m)}/${b(g)})`),{key:y,label:F,timeText:v}}l(n,"formatAddChatDateGroup");function i(){
const c=get("confirm-add-project-chat-btn"),d=get("add-project-chat-status"),u=get("clear-add-projec\
t-chat-selection-btn"),m=t.addChatSelectedIds.size;if(c&&(c.disabled=m===0||t.addChatSubmitting,c.textContent=
t.addChatSubmitting?"\u8FFD\u52A0\u4E2D...":m>0?`${m}\u4EF6\u3092\u8FFD\u52A0`:"\u8FFD\u52A0"),u&&u.
classList.toggle("hidden",m===0||t.addChatSubmitting),d)if(m===1){const g=Array.from(t.addChatSelectedIds)[0],
b=t.addChatSelectedTitles.get(g)||"New Chat";d.textContent=`\u9078\u629E\u4E2D: 1\u4EF6\uFF08${b}\uFF09`}else
m>1?d.textContent=`\u9078\u629E\u4E2D: ${m}\u4EF6`:d.textContent=t.addChatLoading&&!t.addChatItems.length?
"\u30C1\u30E3\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D...":"\u8FFD\u52A0\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044\uFF08\u8907\u6570\u9078\u629E\u53EF\uFF09"}
l(i,"updateAddProjectChatSelectionUi");function a(){const c=get("add-project-chat-list"),d=get("add-\
project-chat-more-btn");if(!c)return;if(t.addChatLoading&&!t.addChatItems.length){const g=["66%","52\
%","74%","58%"];let b='<div class="space-y-1.5" aria-busy="true">';g.forEach(y=>{b+=`<div class="pro\
ject-thread-skeleton-row"><div class="project-thread-skeleton-left"><div class="project-thread-skele\
ton-dot project-thread-skeleton-shimmer"></div><div class="project-thread-skeleton-title project-thr\
ead-skeleton-shimmer" style="width:${y}"></div></div><div class="project-thread-skeleton-dot project\
-thread-skeleton-shimmer"></div></div>`}),b+="</div>",c.innerHTML=b,d&&d.classList.add("hidden"),i();
return}if(!t.addChatItems.length){const g=t.addChatQuery?"\u691C\u7D22\u6761\u4EF6\u306B\u4E00\u81F4\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002":
"\u8FFD\u52A0\u3067\u304D\u308B\u65E2\u5B58\u306E\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002";
c.innerHTML=`<div class="text-xs text-gray-500 py-6 text-center">${escapeHtml(g)}</div>`,d&&d.classList.
add("hidden"),i();return}const u=new Map;t.addChatItems.forEach(g=>{const b=n(g.updated_at);u.has(b.
key)||u.set(b.key,{label:b.label,items:[]}),u.get(b.key).items.push({item:g,timeText:b.timeText})});
let m="";u.forEach(g=>{m+=`<div class="space-y-1.5"><div class="flex items-center justify-between te\
xt-[11px] font-semibold text-gray-400 px-1 pt-1 border-b border-gray-700/70 pb-1"><span class="inlin\
e-flex items-center gap-1.5"><i class="fas fa-calendar-day text-[10px] text-blue-400/80"></i><span>${escapeHtml(
g.label)}</span></span><span class="text-[10px] text-gray-500 font-normal">${g.items.length}\u4EF6</span>\
</div><div class="space-y-1">`,g.items.forEach(({item:b,timeText:y})=>{const v=String(b.id),k=t.addChatSelectedIds.
has(v),_=b.is_bookmarked?'<i class="fas fa-star text-yellow-400 text-[10px] shrink-0"></i>':"",C=b.is_temporary?
'<span class="text-[9px] text-amber-300 border border-amber-500/50 rounded px-1 shrink-0">\u4E00\u6642</span>':
"",L=b.project_name?`<span class="text-[10px] text-amber-300/90 bg-amber-900/30 border border-amber-\
700/40 rounded px-1.5 py-0.5 truncate max-w-[10rem]" title="\u73FE\u5728\u306E\u6240\u5C5E: ${escapeHtml(
b.project_name)}">${escapeHtml(b.project_name)}</span>`:"",F=y?`<span class="text-[10px] text-gray-5\
00 shrink-0 tabular-nums">${escapeHtml(y)}</span>`:"";m+=`<label class="flex items-center gap-2.5 p-\
2 rounded-lg border cursor-pointer transition text-xs ${k?"border-blue-500/80 bg-blue-900/25 text-wh\
ite":"border-gray-700/70 bg-gray-900/60 hover:bg-gray-800/80 text-gray-200"}"><input type="checkbox"\
 name="add-project-chat-check" value="${escapeHtml(v)}" class="accent-blue-500 w-3.5 h-3.5 shrink-0"\
 ${k?"checked":""}><div class="flex items-center gap-1.5 min-w-0 flex-1">${_}<span class="truncate">${escapeHtml(
b.title||"New Chat")}</span>${C}</div><div class="flex items-center gap-1.5 shrink-0">${L}${F}</div>\
</label>`}),m+="</div></div>"}),c.innerHTML=m,d&&(d.classList.toggle("hidden",!t.addChatHasNext),d.disabled=
t.addChatLoading),i()}l(a,"renderAddProjectChatCandidates");async function o(c=!1){const d=typeof window.
getViewingProjectId=="function"?window.getViewingProjectId():null;if(!d)return;c||(t.addChatPage=1,t.
addChatHasNext=!1,t.addChatItems=[]);const u=++t.addChatReqSeq;t.addChatLoading=!0,a();const m=window.
CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.handleThreads||"/api/threads",g=new URLSearchParams(
{page:String(t.addChatPage),q:t.addChatQuery||"",exclude_project_id:d,sort:"updated_desc"});try{const b=await apiFetch(
`${m}?${g.toString()}`);if(u!==t.addChatReqSeq)return;if(!b.ok){t.addChatLoading=!1,a();return}const y=await b.
json();if(u!==t.addChatReqSeq)return;const v=Array.isArray(y.threads)?y.threads:[];if(c){const k=new Set(
t.addChatItems.map(_=>String(_.id)));v.forEach(_=>{const C=String(_.id);k.has(C)||(k.add(C),t.addChatItems.
push(_))})}else t.addChatItems=v;t.addChatHasNext=!!y.has_next,t.addChatHasNext&&(t.addChatPage=Number(
y.next_page||t.addChatPage+1))}catch(b){console.error("Failed to load chat candidates for project:",
b)}finally{u===t.addChatReqSeq&&(t.addChatLoading=!1,a())}}l(o,"loadAddProjectChatCandidates"),window.
openAddProjectChatModal=()=>{if(!(typeof window.getViewingProjectId=="function"?window.getViewingProjectId():
null))return;t.addChatSelectedIds.clear(),t.addChatSelectedTitles.clear(),t.addChatSubmitting=!1,t.addChatQuery=
"",t.addChatItems=[],t.addChatPage=1,t.addChatHasNext=!1;const d=get("add-project-chat-search");d&&(d.
value="");const u=get("add-project-chat-subtitle"),m=typeof window.getViewingProjectDetail=="functio\
n"?window.getViewingProjectDetail():null,g=typeof window.getActiveProjectName=="function"?window.getActiveProjectName():
"",b=m&&m.name||g||"";u&&(u.textContent=b?`\u300C${b}\u300D\u3078\u8FFD\u52A0\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u3092\u9078\u629E\uFF08\u8907\u6570\u9078\u629E\u53EF\uFF09`:
"\u8FFD\u52A0\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u3092\u691C\u7D22\u3057\u3066\u9078\u629E\uFF08\u8907\u6570\u9078\u629E\u53EF\uFF09"),
showModal("add-project-chat-modal"),o(!1),d&&setTimeout(()=>d.focus(),50)},window.closeAddProjectChatModal=
()=>{hideModal("add-project-chat-modal"),t.addChatSearchTimer&&(clearTimeout(t.addChatSearchTimer),t.
addChatSearchTimer=null),t.addChatSelectedIds.clear(),t.addChatSelectedTitles.clear(),t.addChatSubmitting=
!1};function r(){const c=get("project-view-add-chat-btn");c&&(c.onclick=()=>window.openAddProjectChatModal());
const d=get("clear-add-project-chat-selection-btn");d&&(d.onclick=()=>{t.addChatSelectedIds.clear(),
t.addChatSelectedTitles.clear(),a()});const u=get("add-project-chat-list");u&&(u.onchange=y=>{const v=y.
target;if(v&&v.name==="add-project-chat-check"){const k=String(v.value||"");if(!k)return;if(v.checked){
t.addChatSelectedIds.add(k);const _=t.addChatItems.find(C=>String(C.id)===k);t.addChatSelectedTitles.
set(k,_&&_.title||"New Chat")}else t.addChatSelectedIds.delete(k),t.addChatSelectedTitles.delete(k);
a()}});const m=get("add-project-chat-search");m&&(m.oninput=y=>{t.addChatQuery=(y.target&&y.target.value||
"").trim(),t.addChatSearchTimer&&clearTimeout(t.addChatSearchTimer),t.addChatSearchTimer=setTimeout(
()=>o(!1),250)});const g=get("add-project-chat-more-btn");g&&(g.onclick=()=>{t.addChatHasNext&&!t.addChatLoading&&
o(!0)});const b=get("confirm-add-project-chat-btn");b&&(b.onclick=async()=>{const y=Array.from(t.addChatSelectedIds),
v=typeof window.getViewingProjectId=="function"?window.getViewingProjectId():null;if(!y.length||!v||
t.addChatSubmitting)return;t.addChatSubmitting=!0,i();let k=0,_=0,C="";try{for(const L of y)try{const F=await apiFetch(
`/api/threads/${encodeURIComponent(L)}/settings`,{method:"PUT",headers:{"Content-Type":"application/\
json"},body:JSON.stringify({project_id:v})});if(!F.ok){_++;continue}k++;const B=await F.json().catch(
()=>({}));if(B.project_name&&(C=B.project_name),String(currentThreadId||"")===String(L)){const N=typeof window.
getActiveProjectName=="function"?window.getActiveProjectName():"";window.setActiveProjectContext(B.project_id||
v,B.project_name||N||"")}}catch{_++}if(k>0)if(window.closeAddProjectChatModal(),typeof window.loadProjects==
"function"&&await window.loadProjects(),typeof loadThreads=="function"&&loadThreads(),typeof window.
loadProjectThreads=="function"&&await window.loadProjectThreads(v,!1),_>0)showToast(`${k}\u4EF6\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u8FFD\u52A0\u3057\u307E\
\u3057\u305F\uFF08${_}\u4EF6\u5931\u6557\uFF09`,"warning",!0);else{const L=k===1?"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306B\u30C1\u30E3\u30C3\u30C8\u3092\u8FFD\u52A0\u3057\u307E\u3057\u305F":
`${k}\u4EF6\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8${C?`\u300C${C}\u300D`:
""}\u306B\u8FFD\u52A0\u3057\u307E\u3057\u305F`;showToast(L,"success")}else showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),t.addChatSubmitting=!1,i()}catch{showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),t.addChatSubmitting=!1,i()}})}l(r,"bindAddProjectChatUi"),document.addEventListener("DOM\
ContentLoaded",()=>{try{r()}catch(c){console.error("projects add chat init failed",c)}},{once:!0})}),
"initProjectsAddChatModule")();let viewerImages=[],viewerIndex=0,s=null,p=null,z=1,vX=0,vY=0,suppressViewerCloseClick=!1,
viewerClosing=!1,viewerAnimToken=0,viewerHiddenSourceEl=null;function isViewerReducedMotion(){return!!(window.
matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}l(isViewerReducedMotion,"\
isViewerReducedMotion");function setViewerHiddenSource(e){if(viewerHiddenSourceEl&&viewerHiddenSourceEl!==
e){try{viewerHiddenSourceEl.style.visibility=""}catch{}viewerHiddenSourceEl=null}if(e&&e.isConnected)
try{e.style.visibility="hidden",viewerHiddenSourceEl=e}catch{}}l(setViewerHiddenSource,"setViewerHid\
denSource");function getViewerSourceRect(e){if(!e||!e.isConnected)return null;const t=e.getBoundingClientRect();
return!t||t.width<4||t.height<4||t.bottom<=0||t.top>=window.innerHeight||t.right<=0||t.left>=window.
innerWidth?null:t}l(getViewerSourceRect,"getViewerSourceRect");function getViewerTargetRect(e,t){const n=document.
querySelector(".viewer-content"),i=n?n.getBoundingClientRect():{left:0,top:0,width:window.innerWidth,
height:window.innerHeight};let a=e?e.offsetWidth:0,o=e?e.offsetHeight:0;if(!(a>0&&o>0)){const r=e&&e.
naturalWidth||t&&t.naturalWidth||0,c=e&&e.naturalHeight||t&&t.naturalHeight||0;if(r>0&&c>0){const d=Math.
min(i.width||window.innerWidth,window.innerWidth*.96),u=Math.min(i.height||window.innerHeight,window.
innerHeight*.85),m=Math.min(d/r,u/c,1);a=r*m,o=c*m}}return a>0&&o>0?{left:i.left+i.width/2-a/2,top:i.
top+i.height/2-o/2,width:a,height:o}:null}l(getViewerTargetRect,"getViewerTargetRect");function isViewerSourceCover(e){
if(!e||!window.getComputedStyle)return!1;try{return window.getComputedStyle(e).objectFit==="cover"}catch{
return!1}}l(isViewerSourceCover,"isViewerSourceCover");function getViewerSourceCorners(e,t){const n={
tl:0,tr:0,br:0,bl:0};if(!e||!t||!window.getComputedStyle)return n;const i=l(r=>{try{const c=window.getComputedStyle(
r);return{tl:parseFloat(c.borderTopLeftRadius)||0,tr:parseFloat(c.borderTopRightRadius)||0,br:parseFloat(
c.borderBottomRightRadius)||0,bl:parseFloat(c.borderBottomLeftRadius)||0,overflow:c.overflow||""}}catch{
return{tl:0,tr:0,br:0,bl:0,overflow:""}}},"readRadii"),a=i(e);n.tl=a.tl,n.tr=a.tr,n.br=a.br,n.bl=a.bl;
let o=e.parentElement;for(let r=0;o&&r<3;r+=1,o=o.parentElement){const c=o.getBoundingClientRect?o.getBoundingClientRect():
null;if(!c||c.width<=0||c.height<=0)continue;const d=i(o);if(!/(hidden|clip)/.test(d.overflow))continue;
const u=2.5,m=Math.abs(t.top-c.top)<=u,g=Math.abs(t.right-c.right)<=u,b=Math.abs(t.bottom-c.bottom)<=
u,y=Math.abs(t.left-c.left)<=u;m&&y&&(n.tl=Math.max(n.tl,d.tl)),m&&g&&(n.tr=Math.max(n.tr,d.tr)),b&&
g&&(n.br=Math.max(n.br,d.br)),b&&y&&(n.bl=Math.max(n.bl,d.bl))}return n}l(getViewerSourceCorners,"ge\
tViewerSourceCorners");function computeViewerFlipForMode(e,t,n,i=null){if(!e||!t||t.width<=0||t.height<=
0)return null;const a=e.left+e.width/2,o=e.top+e.height/2,r=t.left+t.width/2,c=t.top+t.height/2,d=e.
width/t.width,u=e.height/t.height,m=n?Math.max(d,u):Math.min(d,u),g=Math.max(.05,Math.min(2,m)),b=n&&
g>0?Math.max(0,(t.width-e.width/g)/2):0,y=n&&g>0?Math.max(0,(t.height-e.height/g)/2):0,v=i||{tl:0,tr:0,
br:0,bl:0},k=v.tl>.5||v.tr>.5||v.br>.5||v.bl>.5;let _="inset(0px 0px 0px 0px round 12px 12px 12px 12\
px)";if(b>.5||y>.5||k){const C=(v.tl/g).toFixed(2),L=(v.tr/g).toFixed(2),F=(v.br/g).toFixed(2),B=(v.
bl/g).toFixed(2);_=`inset(${y.toFixed(2)}px ${b.toFixed(2)}px ${y.toFixed(2)}px ${b.toFixed(2)}px ro\
und ${C}px ${L}px ${F}px ${B}px)`}return{dx:a-r,dy:o-c,scale:g,clipPath:_}}l(computeViewerFlipForMode,
"computeViewerFlipForMode");function computeViewerFlipTransform(e,t){return computeViewerFlipForMode(
e,t,!1)}l(computeViewerFlipTransform,"computeViewerFlipTransform");function applyViewerTransform(){const e=get(
"image-viewer-img");e&&(e.style.transform=`translate(${vX}px, ${vY}px) scale(${z})`)}l(applyViewerTransform,
"applyViewerTransform");function resetViewerTransform(){p=null,z=1,vX=vY=0}l(resetViewerTransform,"r\
esetViewerTransform");function resetViewerDragVisuals(e){e&&(e.classList.remove("viewer-dragging"),e.
style.removeProperty("--viewer-drag-bg-alpha"),e.style.removeProperty("--viewer-drag-chrome-opacity"),
e.style.background="",e.style.transition="")}l(resetViewerDragVisuals,"resetViewerDragVisuals");function computeViewerSwipeDismissMetrics(e,t){
const n=Math.max(t||window.innerHeight||600,1),i=Math.min(Math.abs(e)/(n*.45),1);return{progress:i,scale:1-
i*.16,backdropAlpha:.96*(1-i*.72),chromeOpacity:Math.max(0,1-i*2.5)}}l(computeViewerSwipeDismissMetrics,
"computeViewerSwipeDismissMetrics");function shouldViewerSwipeDismiss(e,t,n){const i=Math.max(n||window.
innerHeight||600,1),a=Math.max(72,Math.min(i*.16,140));return Math.abs(e)>=a?!0:Math.abs(t)>=.55&&Math.
abs(e)>=24&&Math.sign(t)===Math.sign(e)}l(shouldViewerSwipeDismiss,"shouldViewerSwipeDismiss");function openImageViewer(e,t="\
.chat-image",n=null){const a=Array.from(document.querySelectorAll(t)).map(r=>({url:r.dataset.viewerSrc||
r.currentSrc||r.src,filename:r.dataset.viewerFilename||r.title||(r.dataset.viewerSrc||r.currentSrc||
r.src).split("/").pop(),element:r}));let o=n?a.findIndex(r=>r.element===n):-1;if(o===-1&&(o=a.findIndex(
r=>r.url===e)),o===-1)return openViewerWithItems([{url:e,filename:e.split("/").pop(),element:n||null}],
0);openViewerWithItems(a,o)}l(openImageViewer,"openImageViewer");function openViewerWithItems(e,t){const n=get(
"image-viewer");if(!n)return;viewerAnimToken+=1,viewerClosing=!1,n.classList.remove("closing","viewe\
r-shared-open"),resetViewerDragVisuals(n),setViewerHiddenSource(null),viewerImages=e,viewerIndex=t>=
0&&t<e.length?t:0,resetViewerTransform(),clearViewerAdjacent();const i=viewerImages[viewerIndex],a=i&&
i.element?i.element:null,o=isViewerReducedMotion()?null:getViewerSourceRect(a);o&&n.classList.add("v\
iewer-shared-open"),n.classList.add("visible"),o?updateViewerState({fade:!1,sourceEl:a,sourceRect:o}):
updateViewerState(),document.addEventListener("keydown",handleViewerKeydown)}l(openViewerWithItems,"\
openViewerWithItems");function finalizeCloseViewer(e){if(e!==viewerAnimToken)return;const t=get("ima\
ge-viewer"),n=get("image-viewer-img"),i=!!(t&&t.classList.contains("closing"));viewerClosing=!1,t&&(i&&
(t.style.transition="none"),t.classList.remove("visible","closing","viewer-shared-open","viewer-drag\
ging","viewer-svg"),t.style.removeProperty("--viewer-drag-bg-alpha"),t.style.removeProperty("--viewe\
r-drag-chrome-opacity"),t.style.background="",i&&(t.offsetWidth,t.style.transition="")),document.removeEventListener(
"keydown",handleViewerKeydown),clearViewerAdjacent(),setViewerHiddenSource(null),n&&(n.onload=n.onerror=
null,n.style.transition=n.style.transform=n.style.opacity=n.style.clipPath=""),viewerImages=[],viewerIndex=
0,s=null,resetViewerTransform()}l(finalizeCloseViewer,"finalizeCloseViewer");function closeImageViewer(e){
const t=get("image-viewer");if(!t||!t.classList.contains("visible"))return;const n=!!(e&&e.immediate)||
isViewerReducedMotion();if(viewerClosing&&!n)return;const i=viewerImages[viewerIndex],a=i&&i.element?
i.element:null,o=n?null:getViewerSourceRect(a),r=get("image-viewer-img"),c=o&&r?getViewerTargetRect(
r,a):null,d=o&&c?computeViewerFlipForMode(o,c,isViewerSourceCover(a),getViewerSourceCorners(a,o)):null,
u=!!(e&&e.fromSwipeDismiss),m=++viewerAnimToken;if(!n&&(d||u)&&r){if(viewerClosing=!0,setViewerHiddenSource(
a),clearViewerAdjacent(),document.removeEventListener("keydown",handleViewerKeydown),t.classList.remove(
"viewer-shared-open"),t.classList.contains("viewer-dragging")){const v=typeof(e&&e.backdropAlpha)=="\
number"?e.backdropAlpha:.96;t.style.transition="none",t.style.background=`rgba(2,6,16,${v.toFixed(3)}\
)`,t.classList.remove("viewer-dragging"),t.style.removeProperty("--viewer-drag-bg-alpha"),t.style.removeProperty(
"--viewer-drag-chrome-opacity"),t.offsetWidth,t.style.transition=""}if(t.classList.add("closing"),t.
style.background="",d)r.style.clipPath="inset(0px 0px 0px 0px round 12px 12px 12px 12px)",r.offsetWidth,
r.style.transition="transform 0.26s var(--ease-out), opacity 0.24s var(--ease-out), clip-path 0.26s \
var(--ease-out)",r.style.transform=`translate(${d.dx}px, ${d.dy}px) scale(${d.scale})`,r.style.clipPath=
d.clipPath,r.style.opacity="1";else{const v=document.querySelector(".viewer-content"),k=v?v.clientHeight:
window.innerHeight,_=(e&&e.swipeDir)>=0?1:-1,C=typeof(e&&e.dragX)=="number"?e.dragX:0;r.offsetWidth,
r.style.transition="transform 0.22s var(--ease-out), opacity 0.22s var(--ease-out)",r.style.transform=
`translate(${C.toFixed(1)}px, ${(_*k*.75).toFixed(1)}px) scale(0.8)`,r.style.opacity="0"}let g=!1;const b=l(
()=>{g||(g=!0,finalizeCloseViewer(m))},"done"),y=l(v=>{(!v||v.target===r&&v.propertyName==="transfor\
m")&&(r.removeEventListener("transitionend",y),b())},"onEnd");r.addEventListener("transitionend",y),
setTimeout(b,d?290:250);return}finalizeCloseViewer(m)}l(closeImageViewer,"closeImageViewer");function clearViewerAdjacent(){
const e=document.querySelector(".viewer-adjacent");e&&e.remove()}l(clearViewerAdjacent,"clearViewerA\
djacent");function renderViewerChrome(){if(!viewerImages.length)return;const e=get("image-viewer-met\
a"),t=document.querySelector(".viewer-nav.prev"),n=document.querySelector(".viewer-nav.next"),i=viewerImages[viewerIndex],
a=get("image-viewer");a&&a.classList.toggle("viewer-svg",!!(i&&i.isSvg));const o=get("viewer-repair-\
svg");if(o){const m=!!(i&&typeof i.onRepair=="function");o.style.display=m?"flex":"none",o.dataset.busy!==
"1"&&(o.disabled=!1,o.innerHTML='<i class="fas fa-screwdriver-wrench" aria-hidden="true"></i><span>\u3053\
\u306E\u56F3\u3092\u4FEE\u6B63</span>')}const r=get("viewer-copy-url");r&&(r.style.display=i&&i.isSvg?
"none":"flex");const c=get("viewer-reuse-image");c&&(c.style.display=i&&i.isSvg?"none":"flex");const d=get(
"viewer-edit-image");d&&(d.style.display=getViewerAttachmentRow(i)?"flex":"none");const u=get("viewe\
r-denoise-image");if(u){const m=!!(i&&isDenoisableStaticImageUrl(i.url,i.filename));u.style.display=
m?"flex":"none"}if(e.innerText=`${viewerIndex+1} / ${viewerImages.length} \u2022 ${i.filename}`,viewerIndex<
viewerImages.length-1){const m=new Image;m.src=viewerImages[viewerIndex+1].url}t.style.display=viewerImages.
length>1?"flex":"none",n.style.display=viewerImages.length>1?"flex":"none",t.style.opacity=viewerIndex>
0?"1":"0.3",n.style.opacity=viewerIndex<viewerImages.length-1?"1":"0.3",t.style.pointerEvents=viewerIndex>
0?"auto":"none",n.style.pointerEvents=viewerIndex<viewerImages.length-1?"auto":"none"}l(renderViewerChrome,
"renderViewerChrome");function getViewerAttachmentRow(e){const t=e&&e.element&&e.element.uploadRow;return t&&
t.isConnected&&t.querySelector(".upload-marker")?t:null}l(getViewerAttachmentRow,"getViewerAttachmen\
tRow");function editCurrentAttachmentImage(){const e=getViewerAttachmentRow(viewerImages[viewerIndex]);
e&&(closeImageViewer({immediate:!0}),openMarkerModalForRow(e))}l(editCurrentAttachmentImage,"editCur\
rentAttachmentImage");function repairCurrentViewerSvg(){if(!viewerImages.length)return;const e=viewerImages[viewerIndex];
if(!e||typeof e.onRepair!="function")return;const t=get("viewer-repair-svg");t&&t.dataset.busy==="1"||
e.onRepair(t,(n,i)=>{if(t&&(delete t.dataset.busy,t.disabled=!1,t.innerHTML='<i class="fas fa-screwd\
river-wrench" aria-hidden="true"></i><span>\u3053\u306E\u56F3\u3092\u4FEE\u6B63</span>'),n&&i&&viewerImages[viewerIndex]===
e){e.url=i;const a=get("image-viewer-img");a&&(a.src=i)}})}l(repairCurrentViewerSvg,"repairCurrentVi\
ewerSvg");async function openAnimeDenoiseForRow(e){if(!e||!e.isConnected)return;const t=e.dataset.uploadId,
n=t&&typeof browserFastLocalFiles!="undefined"?browserFastLocalFiles.get(t):null,i=e.getAttribute("d\
ata-filename"),o=e.getAttribute("data-local-url")||(i?buildFileUrl(i):""),r=(typeof getRowAttachmentName==
"function"?getRowAttachmentName(e):"")||e.dataset.displayName||"image.png";try{await(await ensureAnimeDenoiseLoaded()).
openForAttachmentRow({row:e,blob:n&&n.file?n.file:null,url:o,filename:r,onApplyAttachment:l(async(d,u)=>{
const m=new File([d],u,{type:"image/png"}),g={row:e,uploadId:t,status:e.querySelector(".upload-statu\
s"),bar:e.querySelector(".upload-progress > div")};if(g.status&&(g.status.textContent="\u30CE\u30A4\u30BA\u9664\u53BB\u53CD\u6620\u4E2D..."),
updateUploadRowFile(g,m),browserFastModeEnabled&&t&&typeof browserFastLocalFiles!="undefined"){browserFastLocalFiles.
set(t,{file:m,name:u}),g.status&&(g.status.textContent="\u30CE\u30A4\u30BA\u9664\u53BB\u6E08\u307F"),
updateFilePreview(),showToast("\u6DFB\u4ED8\u753B\u50CF\u3092\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u306B\u66F4\u65B0\u3057\u307E\u3057\u305F",
"success");return}const b=e.getAttribute("data-filename"),y=getRowAttachmentSource(e);b&&!e.dataset.
originalFilename&&(e.dataset.originalFilename=b,e.dataset.originalSource=y,setAttachmentSourceForPath(
b,y)),await uploadFileWithProgress(m,g)?(b&&(currentImageUrls=currentImageUrls.filter(k=>k!==b)),setRowAttachmentSource(
e,"upload"),setRowMarkerState(e,!0),showToast("\u6DFB\u4ED8\u753B\u50CF\u3092\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u306B\u66F4\u65B0\u3057\u307E\u3057\u305F",
"success")):showToast("\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u306E\u53CD\u6620\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),updateFilePreview()},"onApplyAttachment")})}catch(c){showToast(c&&c.message||"\u30CE\u30A4\u30BA\u9664\u53BB\u3092\u8D77\u52D5\u3067\u304D\
\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}}l(openAnimeDenoiseForRow,"openAnimeDenoiseForRow");
function denoiseCurrentViewerImage(){if(!viewerImages.length)return;const e=viewerImages[viewerIndex];
if(!e||!isDenoisableStaticImageUrl(e.url,e.filename))return;const t=e.element&&e.element.uploadRow&&
e.element.uploadRow.isConnected?e.element.uploadRow:null;if(closeImageViewer({immediate:!0}),t){openAnimeDenoiseForRow(
t);return}const n=e.element&&e.element.tagName==="IMG"?e.element:null;openAnimeDenoiseForMessageImage(
n,e.url,e.filename)}l(denoiseCurrentViewerImage,"denoiseCurrentViewerImage");function updateViewerState(e){
if(!viewerImages.length)return;const t=get("image-viewer-img");if(!t)return;const n=viewerImages[viewerIndex],
i=!e||e.fade!==!1,a=e&&e.sourceRect?e.sourceRect:null,o=e&&e.sourceEl||n&&n.element||null,r=viewerAnimToken;
if(resetViewerTransform(),renderViewerChrome(),a){const d=!!(o&&o.tagName==="IMG"&&o.complete&&o.naturalWidth>
0),u=d?o.currentSrc||o.src:"",m=!!(u&&u!==n.url);t.onload=t.onerror=null,t.src=m?u:n.url;const g=l(()=>{
if(r!==viewerAnimToken||viewerClosing)return;const b=getViewerTargetRect(t,o),y=computeViewerFlipForMode(
a,b,isViewerSourceCover(o),getViewerSourceCorners(o,a));if(!y){t.style.transition="transform 0.28s v\
ar(--ease-out), opacity 0.28s var(--ease-out)",t.style.opacity="1",t.style.transform="scale(1)",t.style.
clipPath="";return}setViewerHiddenSource(o),t.style.transition="none",t.style.opacity="1",t.style.transform=
`translate(${y.dx}px, ${y.dy}px) scale(${y.scale})`,t.style.clipPath=y.clipPath,t.offsetWidth,requestAnimationFrame(
()=>{r!==viewerAnimToken||viewerClosing||(t.style.transition="transform 0.3s var(--ease-out), opacit\
y 0.24s var(--ease-out), clip-path 0.3s var(--ease-out)",t.style.transform="translate(0px, 0px) scal\
e(1)",t.style.clipPath="inset(0px 0px 0px 0px round 12px 12px 12px 12px)",setTimeout(()=>{if(r!==viewerAnimToken||
viewerClosing)return;const v=get("image-viewer");v&&v.classList.remove("viewer-shared-open"),t.style.
transition="",t.style.clipPath=""},320))})},"startOpenFlip");if(t.complete&&t.naturalWidth||d?g():(t.
style.transition="none",t.style.opacity="0",t.onload=t.onerror=g),m){const b=new Image;b.onload=()=>{
r===viewerAnimToken&&!viewerClosing&&viewerImages[viewerIndex]===n&&(t.src=n.url)},b.src=n.url}return}
setViewerHiddenSource(o),t.style.transition="none",t.style.transform=i?"scale(0.96)":"translate(0, 0\
) scale(1)",t.style.opacity=i?"0.35":"0";const c=l(()=>{r!==viewerAnimToken||viewerClosing||(t.style.
transition=i?"transform 0.28s var(--ease-out), opacity 0.28s var(--ease-out)":"none",t.style.opacity=
"1",t.style.transform="scale(1)",i||clearViewerAdjacent())},"reveal");i?setTimeout(()=>{r!==viewerAnimToken||
viewerClosing||s&&s.active||(t.src=n.url,t.onload=c,t.onerror=c,t.complete&&t.naturalWidth&&c())},140):
(t.src=n.url,t.onload=c,t.onerror=c,t.complete&&t.naturalWidth&&c())}l(updateViewerState,"updateView\
erState");function navImage(e){const t=viewerIndex+e;t>=0&&t<viewerImages.length&&(clearViewerAdjacent(),
viewerIndex=t,updateViewerState())}l(navImage,"navImage");function getViewerAdjacent(e){const t=document.
querySelector(".viewer-content");if(!t)return null;const n=viewerIndex+e;if(n<0||n>=viewerImages.length)
return null;let i=t.querySelector(".viewer-adjacent");return i||(i=document.createElement("img"),i.className=
"viewer-adjacent",i.alt="",t.appendChild(i)),i.src=viewerImages[n].url,i.dataset.dir=String(e),i}l(getViewerAdjacent,
"getViewerAdjacent");function onViewerTouchStart(e){if(!viewerImages.length||viewerClosing)return;if(e.
touches.length>=2){s&&s.mode==="dismiss"&&resetViewerDragVisuals(get("image-viewer"));const n=e.touches[0],
i=e.touches[1];p={d:Math.hypot(n.clientX-i.clientX,n.clientY-i.clientY)||1,s:z,mx:(n.clientX+i.clientX)/
2,my:(n.clientY+i.clientY)/2,x:vX,y:vY},s=null,e.preventDefault();return}if(e.touches.length!==1)return;
const t=e.touches[0];if(z>1){s={startX:t.clientX,startY:t.clientY,dx:vX,dy:vY};return}s={startX:t.clientX,
startY:t.clientY,lastX:t.clientX,lastY:t.clientY,dx:0,dy:0,vx:0,vy:0,dir:0,mode:null,active:!1,resist:!1,
adjacent:null,lastTime:Date.now()}}l(onViewerTouchStart,"onViewerTouchStart");function onViewerTouchMove(e){
if(viewerClosing)return;if(e.touches.length>=2){if(!p){s&&s.mode==="dismiss"&&resetViewerDragVisuals(
get("image-viewer"));const F=e.touches[0],B=e.touches[1];p={d:Math.hypot(F.clientX-B.clientX,F.clientY-
B.clientY)||1,s:z,mx:(F.clientX+B.clientX)/2,my:(F.clientY+B.clientY)/2,x:vX,y:vY},s=null}const y=e.
touches[0],v=e.touches[1],k=Math.hypot(y.clientX-v.clientX,y.clientY-v.clientY)||1,_=(y.clientX+v.clientX)/
2,C=(y.clientY+v.clientY)/2;z=Math.min(6,Math.max(1,p.s*k/p.d)),z<=1.0001?(z=1,vX=0,vY=0):(vX=p.x+_-
p.mx,vY=p.y+C-p.my);const L=get("image-viewer-img");if(!L)return;e.preventDefault(),L.style.transition=
"none",applyViewerTransform();return}if(p)return;if(z>1&&s&&!s.active){const y=e.touches[0];if(!y)return;
e.preventDefault(),vX=s.dx+y.clientX-s.startX,vY=s.dy+y.clientY-s.startY,applyViewerTransform();return}
if(!s)return;const t=e.touches[0];if(!t)return;const n=t.clientX-s.startX,i=t.clientY-s.startY,a=Date.
now(),o=Math.max(a-s.lastTime,1),r=(t.clientX-s.lastX)/o,c=(t.clientY-s.lastY)/o;if(s.vx=r*.6+s.vx*.4,
s.vy=c*.6+s.vy*.4,s.lastX=t.clientX,s.lastY=t.clientY,s.lastTime=a,s.dx=n,s.dy=i,!s.active){if(Math.
abs(n)<10&&Math.abs(i)<10)return;Math.abs(n)<Math.abs(i)*1.15?(s.active=!0,s.mode="dismiss",clearViewerAdjacent()):
(s.active=!0,s.mode="nav",s.dir=n>0?-1:1,s.adjacent=getViewerAdjacent(s.dir),s.adjacent||(s.resist=!0))}
e.preventDefault();const d=get("image-viewer-img");if(!d)return;const u=document.querySelector(".vie\
wer-content");if(s.mode==="dismiss"){const y=get("image-viewer"),v=u?u.clientHeight:window.innerHeight,
k=computeViewerSwipeDismissMetrics(i,v),_=n*.25;y&&(y.classList.add("viewer-dragging"),y.style.setProperty(
"--viewer-drag-bg-alpha",k.backdropAlpha.toFixed(3)),y.style.setProperty("--viewer-drag-chrome-opaci\
ty",k.chromeOpacity.toFixed(3))),d.style.transition="none",d.style.transform=`translate(${_.toFixed(
1)}px, ${i.toFixed(1)}px) scale(${k.scale.toFixed(4)})`,d.style.opacity="1";return}const m=u?u.clientWidth:
window.innerWidth,g=s.resist?n*.3:n;d.style.transition="none",d.style.transform=`translateX(${g}px) \
scale(${1-Math.min(Math.abs(g)/(m*4),.04)})`,d.style.opacity=String(Math.max(1-Math.min(Math.abs(g)/
(m*.45),.55),.4));const b=s.adjacent;if(b){const y=Number(b.dataset.dir)||0;b.style.transition="none",
b.style.transform=`translate(-50%, -50%) translateX(${y*m+n}px) scale(0.97)`,b.style.opacity=String(
Math.min(Math.abs(n)/(m*.3),1))}}l(onViewerTouchMove,"onViewerTouchMove");function onViewerTouchEnd(){
if(p){p=null,s=null;return}if(!s)return;const e=s;if(s=null,!e.active)return;suppressViewerCloseClick=
!0,setTimeout(()=>{suppressViewerCloseClick=!1},120);const t=get("image-viewer-img");if(!t)return;const n=document.
querySelector(".viewer-content");if(e.mode==="dismiss"){const m=n?n.clientHeight:window.innerHeight,
g=computeViewerSwipeDismissMetrics(e.dy,m),b=e.dx*.25;if(shouldViewerSwipeDismiss(e.dy,e.vy,m)){closeImageViewer(
{fromSwipeDismiss:!0,swipeDir:e.dy>=0?1:-1,dragX:b,backdropAlpha:g.backdropAlpha});return}const y=get(
"image-viewer"),v=viewerAnimToken;y&&(y.style.transition="none",y.style.background=`rgba(2,6,16,${g.
backdropAlpha.toFixed(3)})`,y.classList.remove("viewer-dragging"),y.style.removeProperty("--viewer-d\
rag-bg-alpha"),y.style.removeProperty("--viewer-drag-chrome-opacity"),y.offsetWidth,y.style.transition=
"background 0.24s var(--ease-out)",y.style.background="",setTimeout(()=>{v===viewerAnimToken&&!viewerClosing&&
(y.style.transition="")},260)),t.style.transition="transform 0.26s var(--ease-out), opacity 0.26s va\
r(--ease-out)",t.style.transform="translate(0px, 0px) scale(1)",t.style.opacity="1",setTimeout(()=>{
v===viewerAnimToken&&!viewerClosing&&!s&&(t.style.transition="")},280);return}const i=n?n.clientWidth:
window.innerWidth,a=i*.22,o=e.dir||(e.dx>0?-1:1),r=window.matchMedia&&window.matchMedia("(prefers-re\
duced-motion: reduce)").matches,c=!e.resist&&(Math.abs(e.dx)>a||Math.abs(e.vx)>.45&&Math.sign(e.dx)===
o),d=e.adjacent;if(!c){if(t.style.transition="transform 0.32s var(--ease-out), opacity 0.32s var(--e\
ase-out)",t.style.transform="translateX(0) scale(1)",t.style.opacity="1",d){const m=d;d.style.transition=
"transform 0.32s var(--ease-out), opacity 0.32s var(--ease-out)",d.style.transform=`translate(-50%, \
-50%) translateX(${o*i}px) scale(0.97)`,d.style.opacity="0",setTimeout(()=>{m.isConnected&&m.remove()},
340)}return}if(r){finishSwipeNav(o);return}const u=o*i;t.style.transition="transform 0.3s var(--ease\
-out), opacity 0.3s var(--ease-out)",t.style.transform=`translateX(${u}px) scale(0.96)`,t.style.opacity=
"0.2",d&&(d.style.transition="transform 0.3s var(--ease-out), opacity 0.3s var(--ease-out)",d.style.
transform="translate(-50%, -50%) translateX(0) scale(1)",d.style.opacity="1"),setTimeout(()=>finishSwipeNav(
o),300)}l(onViewerTouchEnd,"onViewerTouchEnd");function finishSwipeNav(e){if(!viewerImages.length||s&&
s.active)return;const t=get("image-viewer");if(!t||!t.classList.contains("visible")){clearViewerAdjacent();
return}const n=viewerIndex+e;n<0||n>=viewerImages.length||(viewerIndex=n,updateViewerState({fade:!1}))}
l(finishSwipeNav,"finishSwipeNav");function handleViewerKeydown(e){e.key==="ArrowLeft"&&navImage(-1),
e.key==="ArrowRight"&&navImage(1),e.key==="Escape"&&closeImageViewer()}l(handleViewerKeydown,"handle\
ViewerKeydown");function downloadCurrentImage(){if(!viewerImages.length)return;const e=viewerImages[viewerIndex],
t=document.createElement("a");t.href=e.url,t.download=e.filename,document.body.appendChild(t),t.click(),
document.body.removeChild(t)}l(downloadCurrentImage,"downloadCurrentImage");function copyCurrentImageUrl(){
if(!viewerImages.length)return;const e=viewerImages[viewerIndex].url,t=new URL(e,window.location.origin).
href;copyToClipboard(t,()=>showToast("\u753B\u50CFURL\u3092\u30B3\u30D4\u30FC\u3057\u307E\u3057\u305F",
"success"),()=>showToast("\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F"))}l(copyCurrentImageUrl,
"copyCurrentImageUrl");function reuseCurrentImage(){if(!viewerImages.length)return;const e=viewerImages[viewerIndex];
let t=e.url;try{const n=new URL(t,window.location.origin);n.pathname.startsWith("/files/")&&(t=decodeURIComponent(
n.pathname.replace("/files/","")))}catch{}t&&(currentImageUrls.includes(t)?showToast("\u3053\u306E\u753B\u50CF\u306F\u65E2\u306B\u6DFB\u4ED8\u3055\u308C\u3066\u3044\u307E\
\u3059","info"):(currentImageUrls.push(t),setAttachmentNameForPath(t,e.filename||""),updateFilePreview(),
showToast("\u753B\u50CF\u3092\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u306B\u8FFD\u52A0\u3057\u307E\u3057\u305F",
"success"),closeImageViewer()))}l(reuseCurrentImage,"reuseCurrentImage");const PROMPT_PRESET_MAX_COUNT=24,
PROMPT_PRESET_NAME_MAX_LEN=40,promptPresetModalState={presets:[],busy:!1,editingId:null,editName:"",
editOverwrite:!1,confirmingDeleteId:null,eventsBound:!1},fetchPromptPresets=l(async()=>{const e=await fetch(
"/api/prompt-presets");if(!e.ok)throw new Error("\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F");
const t=await e.json();return Array.isArray(t&&t.presets)?t.presets:[]},"fetchPromptPresets"),savePromptPresets=l(
async e=>{const t=await fetch("/api/prompt-presets",{method:"PUT",headers:{"Content-Type":"applicati\
on/json","X-CSRF-Token":csrfToken},body:JSON.stringify({presets:e})});if(!t.ok)throw new Error("\u30D7\u30EA\u30BB\u30C3\
\u30C8\u3092\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");const n=await t.json().catch(
()=>({})),i=Array.isArray(n&&n.presets)?n.presets:e;return promptPresetModalState.presets=i,renderWelcomeQuickStart(),
i},"savePromptPresets"),applyPresetObject=l(e=>{e&&(modelChosenManually=!1,restorePromptOptionsForEdit(
{model:e.model,prompt_options:e.options||{}}),modelChosenManually=!0,typeof showToast=="function"&&showToast(
`\u30D7\u30EA\u30BB\u30C3\u30C8\u300C${e.name||""}\u300D\u3092\u9069\u7528\u3057\u307E\u3057\u305F`,
"success"))},"applyPresetObject");window.applyPromptPreset=async e=>{try{const t=(await fetchPromptPresets()).
find(n=>n.id===e);if(!t)return;applyPresetObject(t)}catch(t){showToast(t.message||"\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u9069\u7528\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error")}};const setPromptPresetStatus=l((e,t=!1)=>{const n=get("prompt-preset-status");n&&(n.textContent=
e||"",n.className=t?"text-[11px] text-red-400 min-h-[1em]":"text-[11px] text-sky-300 min-h-[1em]")},
"setPromptPresetStatus"),renderPromptPresetModal=l(()=>{const e=get("prompt-preset-list"),t=get("pro\
mpt-preset-count"),n=get("prompt-preset-current-model"),i=get("prompt-preset-new-name"),a=get("promp\
t-preset-create-btn"),o=get("prompt-preset-limit-note");if(!e)return;const r=Array.isArray(promptPresetModalState.
presets)?promptPresetModalState.presets:[],c=r.length>=PROMPT_PRESET_MAX_COUNT,d=!!promptPresetModalState.
busy;if(t&&(t.textContent=`${r.length} / ${PROMPT_PRESET_MAX_COUNT}`),n){const u=get("model-select"),
m=u?String(u.value||""):"",g=m?getModelNameById(m):"";n.textContent=g?`\u73FE\u5728\u306E\u30E2\u30C7\u30EB: ${g}`:
""}if(i&&(i.disabled=d||c),a&&(a.disabled=d||c),o&&o.classList.toggle("hidden",!c),!r.length){e.innerHTML=
'<div class="text-xs text-gray-400 bg-gray-900/40 border border-dashed border-gray-700 rounded-xl p-\
4 text-center">\u4FDD\u5B58\u3055\u308C\u305F\u30D7\u30EA\u30BB\u30C3\u30C8\u306F\u307E\u3060\u3042\u308A\u307E\u305B\u3093\u3002\u4E0A\u306E\u5165\u529B\u6B04\u304B\u3089\u73FE\u5728\u306E\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3067\u304D\u307E\u3059\u3002</div>';
return}e.innerHTML=r.map((u,m)=>{const g=escapeHtml(String(u.id||"")),b=escapeHtml(String(u.name||"")),
y=escapeHtml(getModelNameById(u.model)),v=promptPresetModalState.editingId===u.id,k=promptPresetModalState.
confirmingDeleteId===u.id,_=d?"disabled":"";if(v){const F=escapeHtml(String(promptPresetModalState.editName||
"")),B=promptPresetModalState.editOverwrite?"checked":"";return`<div class="bg-gray-900/80 border bo\
rder-sky-500/50 rounded-xl p-3 space-y-2.5" data-preset-row="${g}">
                        <input type="text" data-preset-edit-name="${g}" maxlength="${PROMPT_PRESET_NAME_MAX_LEN}\
" value="${F}" placeholder="\u30D7\u30EA\u30BB\u30C3\u30C8\u540D" class="w-full bg-gray-950 border border-gray-600 rounded-lg px-3\
 py-1.5 text-sm text-white" ${_}>
                        <label class="flex items-center gap-2 text-xs text-gray-300 cursor-pointer s\
elect-none">
                            <input type="checkbox" data-preset-edit-overwrite="${g}" class="accent-s\
ky-400 w-4 h-4" ${B} ${_}>
                            <span>\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u30FB\u30AA\u30D7\u30B7\u30E7\u30F3\u3067\u4E0A\u66F8\u304D\u3059\u308B</span>
                        </label>
                        <div class="flex items-center justify-end gap-2">
                            <button type="button" data-preset-action="cancel-edit" data-preset-id="${g}\
" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--ghost text-xs px-3 py-1.5" ${_}\
>\u30AD\u30E3\u30F3\u30BB\u30EB</button>
                            <button type="button" data-preset-action="save-edit" data-preset-id="${g}\
" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--primary text-xs px-3 py-1.5" ${_}\
>\u4FDD\u5B58</button>
                        </div>
                    </div>`}if(k)return`<div class="bg-red-950/30 border border-red-500/40 rounded-x\
l p-3 flex flex-wrap items-center justify-between gap-2" data-preset-row="${g}">
                        <div class="text-xs text-red-200">\u300C${b}\u300D\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F</div>
                        <div class="flex items-center gap-2">
                            <button type="button" data-preset-action="cancel-delete" data-preset-id=\
"${g}" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--ghost text-xs px-3 py-1.5\
" ${_}>\u30AD\u30E3\u30F3\u30BB\u30EB</button>
                            <button type="button" data-preset-action="confirm-delete" data-preset-id\
="${g}" data-progress-no-spinner="true" class="px-3 py-1.5 rounded-lg text-xs font-semibold bg-red-6\
00 hover:bg-red-500 text-white transition" ${_}>\u524A\u9664\u3059\u308B</button>
                        </div>
                    </div>`;const C=d||m===0?"disabled":"",L=d||m===r.length-1?"disabled":"";return`\
<div class="bg-gray-900/60 border border-gray-700/70 rounded-xl p-3 flex flex-wrap items-center just\
ify-between gap-2" data-preset-row="${g}">
                    <div class="min-w-0 flex-1">
                        <div class="text-sm font-medium text-white truncate">\u2699 ${b}</div>
                        <div class="text-[11px] text-gray-400 truncate mt-0.5">${y}</div>
                    </div>
                    <div class="flex items-center gap-1.5 shrink-0">
                        <button type="button" data-preset-action="apply" data-preset-id="${g}" data-\
progress-no-spinner="true" title="\u3053\u306E\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u9069\u7528" class="px-2.5 py-1.5 rounded-lg text-xs font-medium bg\
-sky-600/20 hover:bg-sky-600/35 text-sky-200 border border-sky-500/30 transition" ${_}><i class="fas\
 fa-play mr-1"></i>\u9069\u7528</button>
                        <button type="button" data-preset-action="up" data-preset-id="${g}" data-pro\
gress-no-spinner="true" title="\u4E0A\u3078\u79FB\u52D5" aria-label="\u4E0A\u3078\u79FB\u52D5" class="w-8 h-8 rounded-lg text-xs bg-gray-800\
 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-ce\
nter justify-center" ${C}><i class="fas fa-arrow-up"></i></button>
                        <button type="button" data-preset-action="down" data-preset-id="${g}" data-p\
rogress-no-spinner="true" title="\u4E0B\u3078\u79FB\u52D5" aria-label="\u4E0B\u3078\u79FB\u52D5" class="w-8 h-8 rounded-lg text-xs bg-gray-8\
00 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-\
center justify-center" ${L}><i class="fas fa-arrow-down"></i></button>
                        <button type="button" data-preset-action="edit" data-preset-id="${g}" data-p\
rogress-no-spinner="true" title="\u7DE8\u96C6" aria-label="\u7DE8\u96C6" class="w-8 h-8 rounded-lg text-xs bg-gray-800 h\
over:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-cent\
er justify-center" ${_}><i class="fas fa-pen"></i></button>
                        <button type="button" data-preset-action="delete" data-preset-id="${g}" data\
-progress-no-spinner="true" title="\u524A\u9664" aria-label="\u524A\u9664" class="w-8 h-8 rounded-lg text-xs bg-gray-800\
 hover:bg-red-900/60 text-red-300 border border-gray-700 hover:border-red-500/50 disabled:opacity-40\
 transition flex items-center justify-center" ${_}><i class="fas fa-trash"></i></button>
                    </div>
                </div>`}).join("")},"renderPromptPresetModal"),runPromptPresetMutation=l(async(e,t)=>{
if(promptPresetModalState.busy)return!1;promptPresetModalState.busy=!0,setPromptPresetStatus("\u4FDD\u5B58\u4E2D..."),
renderPromptPresetModal();try{return await savePromptPresets(e),promptPresetModalState.editingId=null,
promptPresetModalState.confirmingDeleteId=null,setPromptPresetStatus(t||"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F"),
typeof showToast=="function"&&showToast(t||"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),!0}catch(n){const i=n&&n.message||"\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return setPromptPresetStatus(i,!0),typeof showToast=="function"&&showToast(i,"error"),!1}finally{promptPresetModalState.
busy=!1,renderPromptPresetModal()}},"runPromptPresetMutation"),createPromptPresetFromModal=l(async()=>{
const e=get("prompt-preset-new-name"),t=e?String(e.value||"").trim().slice(0,PROMPT_PRESET_NAME_MAX_LEN):
"";if(!t){setPromptPresetStatus("\u30D7\u30EA\u30BB\u30C3\u30C8\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
!0),e&&e.focus();return}if(promptPresetModalState.presets.length>=PROMPT_PRESET_MAX_COUNT){setPromptPresetStatus(
`\u30D7\u30EA\u30BB\u30C3\u30C8\u306F\u6700\u5927${PROMPT_PRESET_MAX_COUNT}\u4EF6\u307E\u3067\u4FDD\u5B58\u3067\u304D\u307E\u3059`,
!0);return}const n=capturePromptSettingsBeforeEdit(),i=[...promptPresetModalState.presets,{id:typeof crypto!=
"undefined"&&typeof crypto.randomUUID=="function"?crypto.randomUUID():`preset-${Date.now()}`,name:t,
model:n.model,options:n.prompt_options}];await runPromptPresetMutation(i,"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F")&&
e&&(e.value="")},"createPromptPresetFromModal"),bindPromptPresetModalEvents=l(()=>{if(promptPresetModalState.
eventsBound)return;const e=get("prompt-preset-modal"),t=get("prompt-preset-list"),n=get("prompt-pres\
et-create-btn"),i=get("prompt-preset-new-name");!e||!t||(promptPresetModalState.eventsBound=!0,e.addEventListener(
"click",a=>{a.target===e&&closePromptPresetModal()}),n&&n.addEventListener("click",()=>{createPromptPresetFromModal()}),
i&&i.addEventListener("keydown",a=>{a.key==="Enter"&&!a.isComposing&&(a.preventDefault(),createPromptPresetFromModal())}),
t.addEventListener("input",a=>{const o=a.target;o&&o.dataset&&o.dataset.presetEditName&&(promptPresetModalState.
editName=String(o.value||""))}),t.addEventListener("change",a=>{const o=a.target;o&&o.dataset&&o.dataset.
presetEditOverwrite&&(promptPresetModalState.editOverwrite=!!o.checked)}),t.addEventListener("keydow\
n",a=>{const o=a.target;if(o&&o.dataset&&o.dataset.presetEditName&&a.key==="Enter"&&!a.isComposing){
a.preventDefault();const r=o.dataset.presetEditName,c=Array.from(t.querySelectorAll('[data-preset-ac\
tion="save-edit"]')).find(d=>d.dataset.presetId===r);c&&c.click()}}),t.addEventListener("click",async a=>{
const o=a.target&&a.target.closest?a.target.closest("[data-preset-action]"):null;if(!o||promptPresetModalState.
busy)return;const r=o.dataset.presetAction,c=o.dataset.presetId,d=promptPresetModalState.presets,u=d.
findIndex(m=>m.id===c);if(!(u<0)){if(r==="apply")applyPresetObject(d[u]),closePromptPresetModal();else if(r===
"up"&&u>0){const m=[...d];[m[u-1],m[u]]=[m[u],m[u-1]],await runPromptPresetMutation(m,"\u4E26\u3073\u9806\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F")}else if(r===
"down"&&u<d.length-1){const m=[...d];[m[u],m[u+1]]=[m[u+1],m[u]],await runPromptPresetMutation(m,"\u4E26\u3073\
\u9806\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F")}else if(r==="edit"){promptPresetModalState.editingId=
c,promptPresetModalState.editName=String(d[u].name||""),promptPresetModalState.editOverwrite=!1,promptPresetModalState.
confirmingDeleteId=null,setPromptPresetStatus(""),renderPromptPresetModal();const m=Array.from(t.querySelectorAll(
"[data-preset-edit-name]")).find(g=>g.dataset.presetEditName===c);m&&m.focus()}else if(r==="cancel-e\
dit")promptPresetModalState.editingId=null,setPromptPresetStatus(""),renderPromptPresetModal();else if(r===
"save-edit"){const m=String(promptPresetModalState.editName||"").trim().slice(0,PROMPT_PRESET_NAME_MAX_LEN);
if(!m){setPromptPresetStatus("\u30D7\u30EA\u30BB\u30C3\u30C8\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
!0);return}const g=[...d];if(promptPresetModalState.editOverwrite){const b=capturePromptSettingsBeforeEdit();
g[u]={...g[u],name:m,model:b.model,options:b.prompt_options}}else g[u]={...g[u],name:m};await runPromptPresetMutation(
g,"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F")}else if(r===
"delete")promptPresetModalState.confirmingDeleteId=c,promptPresetModalState.editingId=null,setPromptPresetStatus(
""),renderPromptPresetModal();else if(r==="cancel-delete")promptPresetModalState.confirmingDeleteId=
null,renderPromptPresetModal();else if(r==="confirm-delete"){const m=d.filter(g=>g.id!==c);await runPromptPresetMutation(
m,"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u524A\u9664\u3057\u307E\u3057\u305F")}}}))},"bin\
dPromptPresetModalEvents"),closePromptPresetModal=l(()=>{promptPresetModalState.editingId=null,promptPresetModalState.
confirmingDeleteId=null;const e=get("prompt-preset-modal");e&&(typeof hideModal=="function"?hideModal(
"prompt-preset-modal"):e.classList.add("hidden"))},"closePromptPresetModal");window.closePromptPresetModal=
closePromptPresetModal;const openPromptPresetModal=l(async()=>{const e=get("prompt-preset-modal");if(!e)
return;bindPromptPresetModalEvents(),promptPresetModalState.editingId=null,promptPresetModalState.confirmingDeleteId=
null;const t=get("prompt-preset-new-name");t&&(t.value=""),setPromptPresetStatus("\u8AAD\u307F\u8FBC\u307F\u4E2D..."),
typeof showModal=="function"?showModal("prompt-preset-modal"):e.classList.remove("hidden");try{promptPresetModalState.
presets=await fetchPromptPresets(),setPromptPresetStatus("")}catch(n){promptPresetModalState.presets=
[],setPromptPresetStatus(n&&n.message||"\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F",
!0)}renderPromptPresetModal()},"openPromptPresetModal");window.openPromptPresetModal=openPromptPresetModal,
window.managePromptPresets=openPromptPresetModal;async function sendWaifu2xLocalMessage(e){var N;const t=get(
"prompt-input")?get("prompt-input").value:"",n=Array.from(waifu2xLocalFiles.values()).map(P=>({blob:P&&
P.file?P.file:null,filename:P&&P.file&&P.file.name||"image.png",serverRef:null})).filter(P=>P.blob),
i=collectImageUrlsForSend(),a=n.length+i.length;if(!a){showToast("Waifu2x \u3067\u9AD8\u753B\u8CEA\u5316\u3059\u308B\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044\uFF08PNG / J\
PEG / WebP\uFF09","warning",!0);return}if(a>4){showToast("Waifu2x \u306F\u4E00\u5EA6\u306B4\u679A\u307E\u3067\u51E6\u7406\u3067\u304D\u307E\u3059",
"warning",!0);return}let o,r;try{o=await ensureWaifu2xLoaded(),r=await ensureLocalImageSyncLoaded().
catch(()=>window.LocalImageSync||null)}catch(P){showToast(P&&P.message||"Waifu2x \u30E2\u30B8\u30E5\u30FC\u30EB\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const c=o.normalizeOptions(getWaifu2xOptions()),d=o.formatOptionsSummary(c),u=t.trim()||
`Waifu2x (${d})`,m=currentThreadId||null,g=typeof activeProjectUuid!="undefined"&&activeProjectUuid?
activeProjectUuid:null,b=!!(get("enable-temp-chat")&&get("enable-temp-chat").checked);typeof window.
hideProjectViewForChat=="function"&&window.hideProjectViewForChat(),playSendAnimation();const y=get(
"welcome-screen");y&&y.classList.add("hidden");const v=userAutoScroll&&isChatNearBottom();v||pauseChatAutoScroll();
const k=Array.from(((N=get("file-preview-thumbs"))==null?void 0:N.querySelectorAll("img"))||[]).map(
P=>P.cloneNode(!0)),_=renderMessage(Date.now(),"user",u,i.length?JSON.stringify(i):null,null,null,null,
!1,null,null,null,null,null,null,null,null,v);if(k.length&&!i.length&&_){const P=document.createElement(
"div");P.className="flex gap-2 flex-wrap mt-1",k.forEach(T=>{T.removeAttribute("onclick"),P.appendChild(
T)});const I=_.querySelector(".message-bubble");I&&I.appendChild(P)}get("prompt-input")&&(get("promp\
t-input").value="",get("prompt-input").style.height="auto"),resetUploadState();const C=`waifu2x-loca\
l-${Date.now()}`;get("chat-container").insertAdjacentHTML("beforeend",`<div class="flex justify-star\
t mb-4 ai-pending-row fade-in"><div id="${C}" class="message-bubble ai-pending-bubble bg-gray-700 te\
xt-white p-4 rounded-2xl rounded-tl-none shadow-md relative space-y-2"><div class="text-xs font-semi\
bold text-sky-300 flex items-center gap-2"><i class="fas fa-wand-magic-sparkles" aria-hidden="true">\
</i><span>Waifu2x (\u30ED\u30FC\u30AB\u30EB\u51E6\u7406)</span></div><div class="waifu2x-live-status text-xs text-gray-200">\u6E96\u5099\u4E2D...\
</div><div class="h-2 w-64 max-w-full bg-gray-900 rounded-full overflow-hidden"><div class="waifu2x-\
live-bar h-full bg-sky-500 transition-all duration-150" style="width: 2%"></div></div></div></div>`);
const L=get(C);activeStreamingBubbleId=C,setSendBtnToStopMode(),v&&resumeChatAutoScroll();const F=l(
(P,I)=>{const T=Math.max(0,Math.min(100,Math.round((Number(I)||0)*100)));if(L&&L.isConnected){const O=L.
querySelector(".waifu2x-live-status"),D=L.querySelector(".waifu2x-live-bar");O&&(O.textContent=P),D&&
(D.style.width=`${T}%`)}const A=!!(m&&currentThreadId&&String(currentThreadId)!==String(m));o.updateBgProgressPill(
"waifu2x",{visible:A||!(L&&L.isConnected),label:`Waifu2x: ${P}`,progress:I,onClick:l(()=>{m&&typeof loadMessages==
"function"&&loadMessages(m)},"onClick")})},"updateProgressUi"),B=[];try{for(const A of n)B.push(A);for(const A of i){
const O=await fetch(buildFileUrl(A),{credentials:"same-origin"});if(!O.ok)throw new Error(`\u6DFB\u4ED8\u753B\u50CF\u3092\u8AAD\u307F\u8FBC\u3081\
\u307E\u305B\u3093\u3067\u3057\u305F (HTTP ${O.status})`);const D=await O.blob();B.push({blob:D,filename:A.
split("/").pop()||"image.png",serverRef:A})}const P=[],I=[];for(let A=0;A<B.length;A++){const O=B[A],
D=B.length>1?`[${A+1}/${B.length}] `:"",H=await o.runUpscale(O.blob,c,{onProgress:l((V,W)=>{const X=(A+
W)/B.length;F(`${D}${V}`,X)},"onProgress")}),R=o.buildOutputFilename(O.filename,c),G=H.backend==="we\
bgpu"?"WebGPU":"CPU (WASM)";P.push({blob:H.blob,filename:R,blobUrl:URL.createObjectURL(H.blob),width:H.
width,height:H.height,inputWidth:H.inputWidth,inputHeight:H.inputHeight,elapsed:H.elapsed,backendLabel:G}),
I.push(`${R}: ${H.inputWidth}\xD7${H.inputHeight} \u2192 ${H.width}\xD7${H.height} (${H.elapsed.toFixed(
1)}\u79D2 \u2022 ${G})`)}const T=`**Waifu2x \u30ED\u30FC\u30AB\u30EB\u51E6\u7406\u5B8C\u4E86**\uFF08${d}\
\uFF09
${I.map(A=>`- ${A}`).join(`
`)}`;if(L&&L.isConnected){L.classList.remove("ai-pending-bubble");const A=P.map(H=>renderChatImageHtml(
H.blobUrl,H.blobUrl,H.filename,H.filename,H.filename)).join("<br>"),O=I.map(H=>`<div class="text-[11\
px] font-mono text-gray-300">${escapeHtml(H)}</div>`).join(""),D=P.map((H,R)=>`<a href="${escapeHtml(
H.blobUrl)}" download="${escapeHtml(H.filename)}" class="inline-flex items-center gap-1 px-2.5 py-1 \
rounded bg-sky-600/80 hover:bg-sky-500 text-white text-[11px] font-medium transition"><i class="fas \
fa-download" aria-hidden="true"></i>PNG\u4FDD\u5B58${P.length>1?` (${R+1})`:""}</a>`).join(" ");L.innerHTML=
`<div class="space-y-2">${A}<div class="text-xs text-sky-200 font-medium">Waifu2x \u30ED\u30FC\u30AB\u30EB\u51E6\u7406\u5B8C\u4E86\uFF08${escapeHtml(
d)}\uFF09</div>${O}<div class="flex flex-wrap gap-2 pt-1">${D}</div><div class="text-[10px] text-gra\
y-400">Waifu2x (Local) \u2022 \u7AEF\u672B\u5185\u51E6\u7406</div></div>`,typeof bindChatImages=="fu\
nction"&&bindChatImages(L),v&&scrollToBottom()}else showToast(`Waifu2x \u306E\u9AD8\u753B\u8CEA\u5316\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\uFF08${P.
length}\u679A\uFF09`,"success");if(r&&typeof r.saveOrQueueLocalTurn=="function"){const A=await r.saveOrQueueLocalTurn(
{model:"waifu2x",thread_id:m,project_id:g,temporary_chat:b,message:u,assistant_content:T,userImages:B.
map(O=>({blob:O.blob,filename:O.filename,serverRef:O.serverRef})),outputImages:P.map(O=>({blob:O.blob,
filename:O.filename})),prompt_options:{waifu2x_arch:c.arch,waifu2x_style:c.style,waifu2x_scale:String(
c.scale),waifu2x_noise:String(c.noise)}});if(A&&A.saved&&A.saved.thread_id){if(!m&&!currentThreadId){
currentThreadId=A.saved.thread_id;try{history.replaceState(null,"",`/c/${encodeURIComponent(currentThreadId)}`)}catch{}}
typeof loadThreads=="function"&&loadThreads()}else A&&A.queued&&showToast("\u30AA\u30D5\u30E9\u30A4\u30F3\u306E\u305F\u3081\u7AEF\u672B\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F\u3002\u30AA\u30F3\u30E9\u30A4\u30F3\u5FA9\u5E30\
\u6642\u306B\u81EA\u52D5\u540C\u671F\u3057\u307E\u3059","info",!0)}}catch(P){const I=!!(P&&P.cancelled),
T=I?"Waifu2x \u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F\u3002":P&&P.message||
"Waifu2x \u51E6\u7406\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";L&&L.isConnected&&(L.classList.
remove("ai-pending-bubble"),L.innerHTML=`<div class="text-xs ${I?"text-gray-300":"text-red-300"}">${escapeHtml(
T)}</div>`),showToast(T,I?"info":"error",!I)}finally{o.updateBgProgressPill("waifu2x",{visible:!1}),
activeStreamingBubbleId===C&&(activeStreamingBubbleId=null),setSendBtnToSendMode(),updateFilePreview()}}
l(sendWaifu2xLocalMessage,"sendWaifu2xLocalMessage");async function sendRealEsrganLocalMessage(e){var N;
const t=get("prompt-input")?get("prompt-input").value:"",n=Array.from(waifu2xLocalFiles.values()).map(
P=>({blob:P&&P.file?P.file:null,filename:P&&P.file&&P.file.name||"image.png",serverRef:null})).filter(
P=>P.blob),i=collectImageUrlsForSend(),a=n.length+i.length;if(!a){showToast("Real-ESRGAN \u3067\u9AD8\u753B\u8CEA\u5316\u3059\u308B\u753B\u50CF\u3092\u6DFB\
\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044\uFF08PNG / JPEG / WebP\uFF09","warning",!0);return}if(a>4){
showToast("Real-ESRGAN \u306F\u4E00\u5EA6\u306B4\u679A\u307E\u3067\u51E6\u7406\u3067\u304D\u307E\u3059",
"warning",!0);return}let o,r;try{o=await ensureRealEsrganLoaded(),r=await ensureLocalImageSyncLoaded().
catch(()=>window.LocalImageSync||null)}catch(P){showToast(P&&P.message||"Real-ESRGAN \u30E2\u30B8\u30E5\u30FC\u30EB\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}const c=o.normalizeOptions(getRealEsrganOptions()),d=o.formatOptionsSummary(
c),u=t.trim()||`Real-ESRGAN (${d})`,m=currentThreadId||null,g=typeof activeProjectUuid!="undefined"&&
activeProjectUuid?activeProjectUuid:null,b=!!(get("enable-temp-chat")&&get("enable-temp-chat").checked);
typeof window.hideProjectViewForChat=="function"&&window.hideProjectViewForChat(),playSendAnimation();
const y=get("welcome-screen");y&&y.classList.add("hidden");const v=userAutoScroll&&isChatNearBottom();
v||pauseChatAutoScroll();const k=Array.from(((N=get("file-preview-thumbs"))==null?void 0:N.querySelectorAll(
"img"))||[]).map(P=>P.cloneNode(!0)),_=renderMessage(Date.now(),"user",u,i.length?JSON.stringify(i):
null,null,null,null,!1,null,null,null,null,null,null,null,null,v);if(k.length&&!i.length&&_){const P=document.
createElement("div");P.className="flex gap-2 flex-wrap mt-1",k.forEach(T=>{T.removeAttribute("onclic\
k"),P.appendChild(T)});const I=_.querySelector(".message-bubble");I&&I.appendChild(P)}get("prompt-in\
put")&&(get("prompt-input").value="",get("prompt-input").style.height="auto"),resetUploadState();const C=`\
realesrgan-local-${Date.now()}`;get("chat-container").insertAdjacentHTML("beforeend",`<div class="fl\
ex justify-start mb-4 ai-pending-row fade-in"><div id="${C}" class="message-bubble ai-pending-bubble\
 bg-gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relative space-y-2"><div class="te\
xt-xs font-semibold text-emerald-300 flex items-center gap-2"><i class="fas fa-magnifying-glass-plus\
" aria-hidden="true"></i><span>Real-ESRGAN (\u30ED\u30FC\u30AB\u30EB\u51E6\u7406)</span></div><div class="realesrgan-live-status t\
ext-xs text-gray-200">\u6E96\u5099\u4E2D...</div><div class="h-2 w-64 max-w-full bg-gray-900 rounded-full overflow-\
hidden"><div class="realesrgan-live-bar h-full bg-emerald-500 transition-all duration-150" style="wi\
dth: 2%"></div></div></div></div>`);const L=get(C);activeStreamingBubbleId=C,setSendBtnToStopMode(),
v&&resumeChatAutoScroll();const F=l((P,I)=>{const T=Math.max(0,Math.min(100,Math.round((Number(I)||0)*
100)));if(L&&L.isConnected){const O=L.querySelector(".realesrgan-live-status"),D=L.querySelector(".r\
ealesrgan-live-bar");O&&(O.textContent=P),D&&(D.style.width=`${T}%`)}const A=!!(m&&currentThreadId&&
String(currentThreadId)!==String(m));o.updateBgProgressPill("realesrgan",{visible:A||!(L&&L.isConnected),
label:`Real-ESRGAN: ${P}`,progress:I,onClick:l(()=>{m&&typeof loadMessages=="function"&&loadMessages(
m)},"onClick")})},"updateProgressUi"),B=[];try{for(const A of n)B.push(A);for(const A of i){const O=await fetch(
buildFileUrl(A),{credentials:"same-origin"});if(!O.ok)throw new Error(`\u6DFB\u4ED8\u753B\u50CF\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F (HTTP ${O.
status})`);const D=await O.blob();B.push({blob:D,filename:A.split("/").pop()||"image.png",serverRef:A})}
const P=[],I=[];for(let A=0;A<B.length;A++){const O=B[A],D=B.length>1?`[${A+1}/${B.length}] `:"",H=await o.
runUpscale(O.blob,c,{onProgress:l((V,W)=>{const X=(A+W)/B.length;F(`${D}${V}`,X)},"onProgress")}),R=o.
buildOutputFilename(O.filename,c),G=H.backend==="webgpu"?"WebGPU":"CPU (WASM)";P.push({blob:H.blob,filename:R,
blobUrl:URL.createObjectURL(H.blob),width:H.width,height:H.height,inputWidth:H.inputWidth,inputHeight:H.
inputHeight,elapsed:H.elapsed,backendLabel:G}),I.push(`${R}: ${H.inputWidth}\xD7${H.inputHeight} \u2192 ${H.
width}\xD7${H.height} (${H.elapsed.toFixed(1)}\u79D2 \u2022 ${G})`)}const T=`**Real-ESRGAN \u30ED\u30FC\u30AB\u30EB\u51E6\u7406\u5B8C\u4E86*\
*\uFF08${d}\uFF09
${I.map(A=>`- ${A}`).join(`
`)}`;if(L&&L.isConnected){L.classList.remove("ai-pending-bubble");const A=P.map(H=>renderChatImageHtml(
H.blobUrl,H.blobUrl,H.filename,H.filename,H.filename)).join("<br>"),O=I.map(H=>`<div class="text-[11\
px] font-mono text-gray-300">${escapeHtml(H)}</div>`).join(""),D=P.map((H,R)=>`<a href="${escapeHtml(
H.blobUrl)}" download="${escapeHtml(H.filename)}" class="inline-flex items-center gap-1 px-2.5 py-1 \
rounded bg-emerald-600/80 hover:bg-emerald-500 text-white text-[11px] font-medium transition"><i cla\
ss="fas fa-download" aria-hidden="true"></i>PNG\u4FDD\u5B58${P.length>1?` (${R+1})`:""}</a>`).join("\
 ");L.innerHTML=`<div class="space-y-2">${A}<div class="text-xs text-emerald-200 font-medium">Real-E\
SRGAN \u30ED\u30FC\u30AB\u30EB\u51E6\u7406\u5B8C\u4E86\uFF08${escapeHtml(d)}\uFF09</div>${O}<div cla\
ss="flex flex-wrap gap-2 pt-1">${D}</div><div class="text-[10px] text-gray-400">Real-ESRGAN (Local) \
\u2022 \u7AEF\u672B\u5185\u51E6\u7406</div></div>`,typeof bindChatImages=="function"&&bindChatImages(
L),v&&scrollToBottom()}else showToast(`Real-ESRGAN \u306E\u9AD8\u753B\u8CEA\u5316\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\uFF08${P.
length}\u679A\uFF09`,"success");if(r&&typeof r.saveOrQueueLocalTurn=="function"){const A=await r.saveOrQueueLocalTurn(
{model:"realesrgan",thread_id:m,project_id:g,temporary_chat:b,message:u,assistant_content:T,userImages:B.
map(O=>({blob:O.blob,filename:O.filename,serverRef:O.serverRef})),outputImages:P.map(O=>({blob:O.blob,
filename:O.filename})),prompt_options:{realesrgan_model:c.model,realesrgan_outscale:String(c.outscale),
realesrgan_denoise:String(c.denoise)}});if(A&&A.saved&&A.saved.thread_id){if(!m&&!currentThreadId){currentThreadId=
A.saved.thread_id;try{history.replaceState(null,"",`/c/${encodeURIComponent(currentThreadId)}`)}catch{}}
typeof loadThreads=="function"&&loadThreads()}else A&&A.queued&&showToast("\u30AA\u30D5\u30E9\u30A4\u30F3\u306E\u305F\u3081\u7AEF\u672B\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F\u3002\u30AA\u30F3\u30E9\u30A4\u30F3\u5FA9\u5E30\
\u6642\u306B\u81EA\u52D5\u540C\u671F\u3057\u307E\u3059","info",!0)}}catch(P){const I=!!(P&&P.cancelled),
T=I?"Real-ESRGAN \u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F\u3002":P&&
P.message||"Real-ESRGAN \u51E6\u7406\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";L&&L.isConnected&&
(L.classList.remove("ai-pending-bubble"),L.innerHTML=`<div class="text-xs ${I?"text-gray-300":"text-\
red-300"}">${escapeHtml(T)}</div>`),showToast(T,I?"info":"error",!I)}finally{o.updateBgProgressPill(
"realesrgan",{visible:!1}),activeStreamingBubbleId===C&&(activeStreamingBubbleId=null),setSendBtnToSendMode(),
updateFilePreview()}}l(sendRealEsrganLocalMessage,"sendRealEsrganLocalMessage");const MATH_STEP_TEXT_CMD_RE=/^\\(?:text|mathrm|operatorname|mbox|textrm|textbf|textit|mathsf|mathtt)\b/,
MATH_STEP_DELIM_CMD_RE=/\\(?:left|right|middle|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr)$/,
MATH_STEP_SIMPLE_ATOM_END_RE=/(?:(?:\\(?:pi|theta|alpha|beta|gamma|delta|phi|omega|sqrt\{[^{}]+\})|[0-9]+(?:\.[0-9]+)?|[A-Za-z])(?:(?:\^|_)(?:\{[^{}]+\}|[0-9A-Za-z]))*)+$/,
MATH_STEP_SIMPLE_ATOM_START_RE=/^(?:(?:\\(?:pi|theta|alpha|beta|gamma|delta|phi|omega|sqrt\{[^{}]+\})|[0-9]+(?:\.[0-9]+)?|[A-Za-z])(?:(?:\^|_)(?:\{[^{}]+\}|[0-9A-Za-z]))*)+/;
function extractSlashFractionNumerator(e){let t=e.length;for(;t>0&&e[t-1]===" ";)t-=1;if(t<=0)return null;
const n=e.slice(0,t);if(MATH_STEP_DELIM_CMD_RE.test(n))return null;if(n.endsWith(")")){let o=0,r=-1;
for(let b=t-1;b>=0;b-=1)if(n[b]===")")o+=1;else if(n[b]==="("&&(o-=1,o===0)){r=b;break}if(r<0)return null;
let c=r,d=t-1;n.slice(0,r).endsWith("\\left")&&n.slice(r,t-1).endsWith("\\right")&&(c=r-5,d=t-7);const m=c>
0?n[c-1]:"";if(m==="/"||/[A-Za-z0-9_})]/.test(m))return null;const g=n.slice(r+1,d).trim();return g?
{start:c,value:g}:null}const i=n.match(MATH_STEP_SIMPLE_ATOM_END_RE);if(!i)return null;const a=t-i[0].
length;return a>0&&(n[a-1]==="/"||n[a-1]==="\\")||a>1&&n[a-1]===" "&&n.slice(0,a).trimEnd().endsWith(
"/")?null:{start:a,value:i[0]}}l(extractSlashFractionNumerator,"extractSlashFractionNumerator");function extractSlashFractionDenominator(e,t){
let n=t;const i=e.length;for(;n<i&&e[n]===" ";)n+=1;if(n>=i)return null;let a="",o=n;if(e.startsWith(
"\\left(",n)||e[n]==="("){const c=e.startsWith("\\left(",n),d=c?n+5:n;let u=0,m=-1;for(let b=d;b<i;b+=
1)if(e[b]==="(")u+=1;else if(e[b]===")"&&(u-=1,u===0)){m=b;break}if(m<0||c&&!e.slice(d,m).endsWith("\
\\right"))return null;const g=c?m-6:m;if(a=e.slice(d+1,g).trim(),!a)return null;o=m+1}else{const c=e.
slice(n).match(MATH_STEP_SIMPLE_ATOM_START_RE);if(!c)return null;a=c[0],o=n+a.length}let r=o;for(;r<
i&&e[r]===" ";)r+=1;return r<i&&e[r]==="/"?null:{value:a,end:o}}l(extractSlashFractionDenominator,"e\
xtractSlashFractionDenominator");function convertSlashFractionsInLatex(e){if(!e||!e.includes("/"))return e;
let t="",n=0;const i=e.length;for(;n<i;){const a=e.slice(n).match(MATH_STEP_TEXT_CMD_RE);if(a){let o=n+
a[0].length;for(;o<i&&e[o]===" ";)o+=1;if(o<i&&e[o]==="{"){let r=0,c=o;for(;c<i;){if(e[c]==="\\"&&c+
1<i){c+=2;continue}if(e[c]==="{")r+=1;else if(e[c]==="}"&&(r-=1,r===0)){c+=1;break}c+=1}t+=e.slice(n,
c),n=c;continue}}if(e[n]==="\\"&&n+1<i){t+=e.slice(n,n+2),n+=2;continue}if(e[n]==="/"){const o=extractSlashFractionNumerator(
t),r=o?extractSlashFractionDenominator(e,n+1):null;if(o&&r){t=t.slice(0,o.start)+`\\frac{${o.value}}\
{${r.value}}`,n=r.end;continue}}t+=e[n],n+=1}return t}l(convertSlashFractionsInLatex,"convertSlashFr\
actionsInLatex");function normalizeMathStepSlashFractions(e){const t=String(e||"");if(!t.includes("/"))
return t;const n=t.split(`
`);let i=null;const a=l(r=>{let c="",d=0;const u=r.length;for(;d<u;){if(r[d]==="`"){let m=d;for(;m<u&&
r[m]==="`";)m+=1;const g=r.slice(d,m),b=r.indexOf(g,m);if(b>=0){c+=r.slice(d,b+g.length),d=b+g.length;
continue}}if(r[d]==="\\"&&d+1<u&&(r[d+1]==="("||r[d+1]==="[")){const m=r[d+1]==="("?"\\)":"\\]",g=r.
indexOf(m,d+2);if(g>=0){c+=r.slice(d,d+2)+convertSlashFractionsInLatex(r.slice(d+2,g))+m,d=g+2;continue}}
if(r[d]==="$"&&(d===0||r[d-1]!=="\\")){const m=d+1<u&&r[d+1]==="$",g=m?2:1;let b=-1;for(let y=d+g;y<
u;y+=1){if(r[y]==="\\"){y+=1;continue}if(r[y]==="$"){if(m){if(y+1<u&&r[y+1]==="$"){b=y;break}}else if(y+
1>=u||r[y+1]!=="$"){b=y;break}}}if(b>d+g){const y=r.slice(d+g,b);if(y.trim()){c+=r.slice(d,d+g)+convertSlashFractionsInLatex(
y)+r.slice(b,b+g),d=b+g;continue}}}c+=r[d],d+=1}return c},"convertLine");let o=null;return n.map(r=>{
if(i){const d=r.trim();return d.length>=i.length&&d[0]===i[0]&&/^(`+|~+)$/.test(d)&&(i=null),r}else{
const d=r.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);if(d&&!(d[1][0]==="`"&&d[2].includes("`")))return i=d[1],
r}const c=r.trim();return o?c===o?(o=null,r):convertSlashFractionsInLatex(r):c==="$$"||c==="\\["?(o=
c==="$$"?"$$":"\\]",r):a(r)}).join(`
`)}l(normalizeMathStepSlashFractions,"normalizeMathStepSlashFractions"),window.normalizeMathStepSlashFractions=
normalizeMathStepSlashFractions;const MATH_STEPS_SWIPE_LOCK_PX=16,MATH_STEPS_SWIPE_VERT_CANCEL_PX=22,
MATH_STEPS_SWIPE_RATIO=1.5,MATH_STEPS_SWIPE_MIN_THRESHOLD_PX=64,MATH_STEPS_SWIPE_MAX_THRESHOLD_PX=108,
MATH_STEPS_SWIPE_WIDTH_RATIO=.22,MATH_STEPS_SWIPE_FLICK_MIN_PX=32,MATH_STEPS_SWIPE_FLICK_VELOCITY=.42,
MATH_STEPS_SWIPE_BOUNDARY_MAX_PX=28,MATH_STEPS_TRANSITION_MS=300,MATH_STEPS_TRANSITION_GAP_PX=16,MATH_STEPS_SCROLL_TOP_MARGIN_PX=12,
mathStepsActiveTransitions=new WeakMap;function mathStepsMotionDisabled(){try{return typeof mathStepsReducedMotion==
"function"&&mathStepsReducedMotion()?!0:!!(window.matchMedia&&window.matchMedia("(prefers-reduced-mo\
tion: reduce)").matches)}catch{return!1}}l(mathStepsMotionDisabled,"mathStepsMotionDisabled");function finishMathStepsBodyTransition(e){
if(!e)return;const t=mathStepsActiveTransitions.get(e);t&&(t.timer&&window.clearTimeout(t.timer),mathStepsActiveTransitions.
delete(e)),e.querySelectorAll(":scope > .math-steps-pane.is-outgoing").forEach(i=>i.remove());const n=e.
querySelector(":scope > .math-steps-pane.is-incoming");if(n){const i=document.createDocumentFragment();
for(;n.firstChild;)i.appendChild(n.firstChild);n.replaceWith(i)}e.classList.remove("is-transitioning",
"math-steps-anim-next","math-steps-anim-prev","math-steps-anim-fade"),e.style.height="",e.style.transition=
"",e.style.transform="",e.style.opacity=""}l(finishMathStepsBodyTransition,"finishMathStepsBodyTrans\
ition");function captureMathStepsOutgoingPane(e,t,n){if(!e||!t||mathStepsMotionDisabled())return null;
const i=e.querySelector(".math-steps-body");if(!i||(finishMathStepsBodyTransition(i),t!=="next"&&t!==
"prev")||!i.childNodes.length)return null;const a=document.createElement("div");a.className="math-st\
eps-pane is-outgoing",a.setAttribute("aria-hidden","true"),Array.from(i.childNodes).forEach(d=>{a.appendChild(
d.cloneNode(!0))});const o=i.offsetHeight,r=i.clientWidth||320,c=Number.isFinite(Number(n))?Number(n):
0;return{outgoing:a,height:o,width:r,startDx:c}}l(captureMathStepsOutgoingPane,"captureMathStepsOutg\
oingPane"),window.captureMathStepsOutgoingPane=captureMathStepsOutgoingPane;function animateMathStepsTransition(e,t,n){
if(!e||!t||mathStepsMotionDisabled())return;const i=e.querySelector(".math-steps-body");if(!i)return;
const a=e.querySelector(".math-steps-title");if(a&&a.classList.remove("math-steps-title-anim","math-\
steps-title-next","math-steps-title-prev"),(t==="next"||t==="prev")&&n&&n.outgoing){const c=document.
createElement("div");for(c.className="math-steps-pane is-incoming";i.firstChild;)c.appendChild(i.firstChild);
i.appendChild(c);const d=Math.max(48,c.offsetHeight||i.scrollHeight||n.height),u=Math.max(48,n.height||
d),m=Math.max(160,n.width||i.clientWidth||320)+MATH_STEPS_TRANSITION_GAP_PX,g=t==="next"?1:-1,b=Math.
max(-m,Math.min(m,n.startDx||0)),y=n.outgoing;i.appendChild(y),i.classList.add("is-transitioning",t===
"next"?"math-steps-anim-next":"math-steps-anim-prev"),i.style.height=`${u}px`,y.style.transition="no\
ne",c.style.transition="none",y.style.transform=`translate3d(${b.toFixed(1)}px, 0, 0)`,c.style.transform=
`translate3d(${(g*m+b).toFixed(1)}px, 0, 0)`;try{i.offsetWidth}catch{}const v=`transform ${MATH_STEPS_TRANSITION_MS}\
ms cubic-bezier(0.22, 1, 0.36, 1)`;if(y.style.transition=v,c.style.transition=v,i.style.height=`${d}\
px`,y.style.transform=`translate3d(${(-g*m).toFixed(1)}px, 0, 0)`,c.style.transform="translate3d(0, \
0, 0)",a&&a.textContent){try{a.offsetWidth}catch{}a.classList.add(t==="next"?"math-steps-title-next":
"math-steps-title-prev")}const k=l(()=>{finishMathStepsBodyTransition(i),a&&a.classList.remove("math\
-steps-title-anim","math-steps-title-next","math-steps-title-prev")},"cleanup"),_=window.setTimeout(
k,MATH_STEPS_TRANSITION_MS+40);mathStepsActiveTransitions.set(i,{timer:_}),c.addEventListener("trans\
itionend",C=>{C.target===c&&C.propertyName==="transform"&&k()},{once:!0});return}finishMathStepsBodyTransition(
i);const o=t==="next"?"math-steps-anim-next":t==="prev"?"math-steps-anim-prev":"math-steps-anim-fade";
try{i.offsetWidth}catch{}i.classList.add(o),a&&a.textContent&&a.classList.add("math-steps-title-anim");
const r=l(()=>{i.classList.remove(o),a&&a.classList.remove("math-steps-title-anim","math-steps-title\
-next","math-steps-title-prev")},"cleanup");i.addEventListener("animationend",r,{once:!0}),window.setTimeout(
r,340)}l(animateMathStepsTransition,"animateMathStepsTransition"),window.animateMathStepsTransition=
animateMathStepsTransition;function scrollMathStepsBubbleTop(e){if(!e||!e.isConnected)return!1;const t=typeof get==
"function"?get("chat-container"):document.getElementById("chat-container");if(!t)return!1;const n=e.
closest(".message-bubble")||e.closest(".message-group")||e;if(!n||typeof n.getBoundingClientRect!="f\
unction")return!1;try{typeof pauseChatAutoScroll=="function"&&pauseChatAutoScroll()}catch{}const i=t.
getBoundingClientRect();let a=i.top;try{[".main-chrome-header","#top-model-bar","#total-token-bar","\
#project-chat-banner"].forEach(m=>{const g=document.querySelector(m);if(!g||g.classList.contains("hi\
dden"))return;const b=g.getBoundingClientRect();b.height>0&&b.bottom>a&&b.top<i.bottom&&(a=Math.max(
a,b.bottom))})}catch{}const o=n.getBoundingClientRect(),r=t.scrollTop+(o.top-a)-MATH_STEPS_SCROLL_TOP_MARGIN_PX,
c=Math.max(0,t.scrollHeight-t.clientHeight),d=Math.max(0,Math.min(c,Math.round(r))),u=mathStepsMotionDisabled()?
"auto":"smooth";try{typeof t.scrollTo=="function"?t.scrollTo({top:d,behavior:u}):t.scrollTop=d}catch{
t.scrollTop=d}return!0}l(scrollMathStepsBubbleTop,"scrollMathStepsBubbleTop"),window.scrollMathStepsBubbleTop=
scrollMathStepsBubbleTop;function scrollMathStepsAllItem(e,t){if(!e||!e.isConnected)return!1;const n=typeof get==
"function"?get("chat-container"):document.getElementById("chat-container");if(!n)return!1;const i=Math.
max(0,Number(t)||0),a=e.querySelector(`.math-steps-all-item[data-step-index="${i}"]`)||e.querySelector(
".math-steps-all-item.is-current");if(!a||typeof a.getBoundingClientRect!="function")return!1;try{typeof pauseChatAutoScroll==
"function"&&pauseChatAutoScroll()}catch{}const o=n.getBoundingClientRect();let r=o.top;try{[".main-c\
hrome-header","#top-model-bar","#total-token-bar","#project-chat-banner"].forEach(y=>{const v=document.
querySelector(y);if(!v||v.classList.contains("hidden"))return;const k=v.getBoundingClientRect();k.height>
0&&k.bottom>r&&k.top<o.bottom&&(r=Math.max(r,k.bottom))});const b=e.querySelector(".math-steps-heade\
r");if(b){const y=b.getBoundingClientRect();y.height>0&&(r+=Math.min(y.height,84))}}catch{}const c=a.
getBoundingClientRect(),d=n.scrollTop+(c.top-r)-MATH_STEPS_SCROLL_TOP_MARGIN_PX,u=Math.max(0,n.scrollHeight-
n.clientHeight),m=Math.max(0,Math.min(u,Math.round(d))),g=mathStepsMotionDisabled()?"auto":"smooth";
try{typeof n.scrollTo=="function"?n.scrollTo({top:m,behavior:g}):n.scrollTop=m}catch{n.scrollTop=m}return!0}
l(scrollMathStepsAllItem,"scrollMathStepsAllItem"),window.scrollMathStepsAllItem=scrollMathStepsAllItem;
function canMathStepsAncestorScrollX(e,t,n){let i=e&&e.nodeType===1?e:e?e.parentElement:null;for(;i&&
i!==t&&i!==document.body;){if(i.scrollWidth>i.clientWidth+2){let a="";try{a=window.getComputedStyle(
i).overflowX||""}catch{}if((a==="auto"||a==="scroll")&&(n<0&&i.scrollLeft+i.clientWidth<i.scrollWidth-
2||n>0&&i.scrollLeft>2))return!0}i=i.parentElement}return!1}l(canMathStepsAncestorScrollX,"canMathSt\
epsAncestorScrollX");function isMathStepsSwipeInteractiveTarget(e){return!e||typeof e.closest!="func\
tion"?!1:!!e.closest("button, a, input, textarea, select, [data-math-steps-action]")}l(isMathStepsSwipeInteractiveTarget,
"isMathStepsSwipeInteractiveTarget");function resetMathStepsSwipeTransform(e,t){if(e){if(e.classList.
remove("is-swiping"),t&&!mathStepsMotionDisabled()){e.style.transition="transform 220ms cubic-bezier\
(0.22, 1, 0.36, 1)",e.style.transform="translate3d(0, 0, 0)",window.setTimeout(()=>{e.style.transition=
"",e.style.transform=""},240);return}e.style.transition="",e.style.transform=""}}l(resetMathStepsSwipeTransform,
"resetMathStepsSwipeTransform");function initMathStepsSwipeGesture(){if(window.__mathStepsSwipeInitialized)
return;window.__mathStepsSwipeInitialized=!0;let e=null;const t=l((n,i)=>{if(!e||n&&n.pointerId!==e.
pointerId)return;const a=e;e=null;const o=a.body;if(!a.locked||a.locked!=="h"){resetMathStepsSwipeTransform(
o,!1);return}const r=i?0:a.effectiveDx,c=typeof performance!="undefined"?performance.now():Date.now(),
d=Math.max(1,c-a.lockTime),u=r/d,m=Math.max(1,c-a.prevTime),g=(a.lastClientX-a.prevClientX)/m,b=Math.
abs(g)>Math.abs(u)?g:u,y=b===0||b*r>0,v=o.clientWidth||320,k=Math.max(MATH_STEPS_SWIPE_MIN_THRESHOLD_PX,
Math.min(MATH_STEPS_SWIPE_MAX_THRESHOLD_PX,Math.round(v*MATH_STEPS_SWIPE_WIDTH_RATIO))),_=Math.abs(r)>=
k||y&&Math.abs(r)>=MATH_STEPS_SWIPE_FLICK_MIN_PX&&Math.abs(b)>=MATH_STEPS_SWIPE_FLICK_VELOCITY;if(!i&&
_&&typeof window.navigateMathStepsStep=="function"){const C=r<0?1:-1,L=a.visualDx;if(o.classList.remove(
"is-swiping"),o.style.transition="",o.style.transform="",window.navigateMathStepsStep(a.root,C,{relative:!0,
releaseDx:L,scrollToBubbleTop:!0,source:"swipe"}))return}resetMathStepsSwipeTransform(o,!0)},"finish\
Swipe");document.addEventListener("pointerdown",n=>{if(!n||!n.isPrimary||n.pointerType==="mouse"||isMathStepsSwipeInteractiveTarget(
n.target))return;const i=n.target&&n.target.closest?n.target.closest(".math-steps-body, .math-steps-\
header"):null;if(!i)return;const a=i.closest(".math-steps");if(!a||a.getAttribute("data-show-all")===
"1"||Number(a.getAttribute("data-total")||0)<=1)return;try{const d=window.getSelection?window.getSelection():
null;if(d&&String(d.toString()||"").trim())return}catch{}const r=a.querySelector(".math-steps-body");
if(!r)return;const c=typeof performance!="undefined"?performance.now():Date.now();e={pointerId:n.pointerId,
root:a,body:r,startTarget:n.target,startX:n.clientX,startY:n.clientY,lockX:n.clientX,lockTime:c,prevClientX:n.
clientX,prevTime:c,lastClientX:n.clientX,effectiveDx:0,visualDx:0,locked:null}},{passive:!0}),document.
addEventListener("pointermove",n=>{if(!e||n.pointerId!==e.pointerId)return;const i=n.clientX-e.startX,
a=n.clientY-e.startY,o=typeof performance!="undefined"?performance.now():Date.now();if(!e.locked){if(Math.
abs(a)>=MATH_STEPS_SWIPE_VERT_CANCEL_PX&&Math.abs(i)<Math.abs(a)*MATH_STEPS_SWIPE_RATIO){e.locked="v";
return}if(Math.abs(i)<MATH_STEPS_SWIPE_LOCK_PX)return;if(Math.abs(i)<Math.abs(a)*MATH_STEPS_SWIPE_RATIO){
e.locked="v";return}if(canMathStepsAncestorScrollX(e.startTarget,e.body,i)){e.locked="v";return}e.locked=
"h",e.lockX=n.clientX,e.lockTime=o,e.prevClientX=n.clientX,e.prevTime=o,e.lastClientX=n.clientX,finishMathStepsBodyTransition(
e.body),e.body.classList.add("is-swiping"),e.body.style.transition="none";return}if(e.locked!=="h")return;
o-e.prevTime>=16&&(e.prevClientX=e.lastClientX,e.prevTime=o),e.lastClientX=n.clientX;const r=n.clientX-
e.lockX;e.effectiveDx=r;const c=Number(e.root.getAttribute("data-current")||0),d=Number(e.root.getAttribute(
"data-total")||1),u=e.root.getAttribute("data-streaming")==="1",m=r<0&&(c>=d-1||u&&c>=d-1),g=r>0&&c<=
0,b=m||g,y=Math.max(160,(e.body.clientWidth||320)*.65),v=b?Math.max(-MATH_STEPS_SWIPE_BOUNDARY_MAX_PX,
Math.min(MATH_STEPS_SWIPE_BOUNDARY_MAX_PX,r*.22)):Math.max(-y,Math.min(y,r));e.visualDx=v,mathStepsMotionDisabled()||
(e.body.style.transform=`translate3d(${v.toFixed(1)}px, 0, 0)`)},{passive:!0}),document.addEventListener(
"pointerup",n=>t(n,!1),{passive:!0}),document.addEventListener("pointercancel",n=>t(n,!0),{passive:!0}),
document.addEventListener("keydown",n=>{if(!n||n.key!=="ArrowRight"&&n.key!=="ArrowLeft"||n.altKey||
n.ctrlKey||n.metaKey||n.shiftKey)return;const i=document.activeElement;if(!i||typeof i.closest!="fun\
ction"||i.closest('input, textarea, select, [contenteditable="true"]'))return;const a=i.closest(".ma\
th-steps");if(!a||a.getAttribute("data-show-all")==="1"||typeof window.navigateMathStepsStep!="funct\
ion")return;const o=n.key==="ArrowRight"?1:-1;window.navigateMathStepsStep(a,o,{relative:!0,scrollToBubbleTop:!0,
source:"key"})&&n.preventDefault()})}l(initMathStepsSwipeGesture,"initMathStepsSwipeGesture"),window.
initMathStepsSwipeGesture=initMathStepsSwipeGesture,document.addEventListener("DOMContentLoaded",()=>{
try{initMathStepsSwipeGesture()}catch(e){console.error("math steps swipe init failed",e)}},{once:!0});
const MATH_STEPS_REPAIR_DIAGRAM_ROUTE="/api/math_steps/repair_diagram";let activeMathStepContext=null,
editingMathStepContext=null,editingMathStepSuppressed=!1;const dismissedMathStepKeys=new Set;function mathStepContextKey(e){
return e?`${e.messageId||""}:${e.stepIndex}`:""}l(mathStepContextKey,"mathStepContextKey");function extractMathStepAttachment(e){
try{let t=e;typeof t=="string"&&(t=JSON.parse(t));const n=t&&typeof t=="object"?t.attached_step:null;
if(!n||typeof n!="object")return null;const i=Math.max(0,Number(n.step_index)||0),a=Math.max(i+1,Number(
n.total_steps)||1),o=n.message_id;return{messageId:o!=null&&/^\d+$/.test(String(o))?Number(o):null,stepIndex:i,
totalSteps:a,title:String(n.title||"").trim()}}catch{return null}}l(extractMathStepAttachment,"extra\
ctMathStepAttachment");function resolveMathStepBodyFromMessage(e,t){if(!e||!Array.isArray(allMessages))
return{body:"",title:"",totalSteps:0};try{const n=allMessages.find(m=>String(m.id)===String(e));if(!n||
!n.content)return{body:"",title:"",totalSteps:0};const i=parseMathSteps(n.content);if(!i||!i.length)
return{body:"",title:"",totalSteps:0};const a=normalizeMathStepsMessageState(n.math_steps_state),o=buildMathStepsDisplaySteps(
i,a.expanded);if(!o||!o.length||t<0||t>=o.length)return{body:"",title:"",totalSteps:o?o.length:0};const r=o[t],
c={steps:o,simplified:a.simplified,showOriginal:new Set},d=mathStepsStepMarkdown(c,t);return{body:prepareMathStepsCopyText(
d)||"",title:String(r&&r.title||"").trim(),totalSteps:o.length}}catch{return{body:"",title:"",totalSteps:0}}}
l(resolveMathStepBodyFromMessage,"resolveMathStepBodyFromMessage");function restoreMathStepContextForEdit(e){
const t=extractMathStepAttachment(e);if(!t){editingMathStepContext=null,editingMathStepSuppressed=!0,
syncMathStepContextBar();return}const n=resolveMathStepBodyFromMessage(t.messageId,t.stepIndex),i=Math.
max(t.stepIndex+1,t.totalSteps,n.totalSteps||1);editingMathStepContext={root:null,messageId:t.messageId,
stepIndex:t.stepIndex,totalSteps:i,title:t.title||n.title||"",body:n.body||""},editingMathStepSuppressed=
!1,syncMathStepContextBar()}l(restoreMathStepContextForEdit,"restoreMathStepContextForEdit"),window.
restoreMathStepContextForEdit=restoreMathStepContextForEdit;function resetMathStepEditContext(){editingMathStepContext=
null,editingMathStepSuppressed=!1,syncMathStepContextBar()}l(resetMathStepEditContext,"resetMathStep\
EditContext"),window.resetMathStepEditContext=resetMathStepEditContext;function syncMathStepContextBar(){
const e=typeof get=="function"?get("math-step-context-bar"):document.getElementById("math-step-conte\
xt-bar"),t=typeof get=="function"?get("math-step-context-text"):document.getElementById("math-step-c\
ontext-text");if(!e)return;const n=!!(mathStepsUiState.master&&mathStepsUiState.enabled);let i=null,
a=!1;if(editingMathStepContext?(i=editingMathStepContext,a=!0):editingMathStepSuppressed||(i=activeMathStepContext,
a=!!(n&&i&&i.body&&!dismissedMathStepKeys.has(mathStepContextKey(i)))),e.classList.toggle("visible",
a),a&&t&&i){const o=`\u8868\u793A\u4E2D: \u30B9\u30C6\u30C3\u30D7 ${i.stepIndex+1}/${i.totalSteps}${i.
title?` ${i.title}`:""}`;t.textContent=o}}l(syncMathStepContextBar,"syncMathStepContextBar"),window.
syncMathStepContextBar=syncMathStepContextBar;function setActiveMathStepFromRoot(e){if(!e)return;const t=getMathStepsRootState(
e);if(!t||!t.steps||!t.steps.length)return;const n=e.getAttribute("data-message-id")||"";if(t.showAll||
t.streaming){activeMathStepContext&&activeMathStepContext.root===e&&(activeMathStepContext=null,syncMathStepContextBar());
return}const i=t.steps[t.current];if(!i)return;const a=mathStepsStepMarkdown(t,t.current),o=prepareMathStepsCopyText(
a);o&&(activeMathStepContext={root:e,messageId:n&&/^\d+$/.test(String(n))?Number(n):null,stepIndex:t.
current,totalSteps:t.steps.length,title:String(i.title||"").trim(),body:o},syncMathStepContextBar())}
l(setActiveMathStepFromRoot,"setActiveMathStepFromRoot"),window.setActiveMathStepFromRoot=setActiveMathStepFromRoot;
function clearMathStepContext(){editingMathStepContext?(editingMathStepContext=null,editingMathStepSuppressed=
!0):activeMathStepContext&&!editingMathStepSuppressed&&dismissedMathStepKeys.add(mathStepContextKey(
activeMathStepContext)),syncMathStepContextBar()}l(clearMathStepContext,"clearMathStepContext"),window.
clearMathStepContext=clearMathStepContext;function collectMathStepsCurrentStepContext(){if(!mathStepsUiState.
master||!mathStepsUiState.enabled)return null;if(editingMathStepContext)return editingMathStepContext.
body?{message_id:editingMathStepContext.messageId,step_index:editingMathStepContext.stepIndex,total_steps:editingMathStepContext.
totalSteps,title:editingMathStepContext.title,body:editingMathStepContext.body}:null;if(editingMathStepSuppressed)
return null;const e=activeMathStepContext;return!e||!e.body||dismissedMathStepKeys.has(mathStepContextKey(
e))?null:{message_id:e.messageId,step_index:e.stepIndex,total_steps:e.totalSteps,title:e.title,body:e.
body}}l(collectMathStepsCurrentStepContext,"collectMathStepsCurrentStepContext"),window.collectMathStepsCurrentStepContext=
collectMathStepsCurrentStepContext;function closeAllMathSvgRepairBars(e=null){document.querySelectorAll(
".mathsvg-render.is-repair-open").forEach(t=>{t!==e&&t.classList.remove("is-repair-open")})}l(closeAllMathSvgRepairBars,
"closeAllMathSvgRepairBars");function ensureMathSvgRepairBar(e){if(!e)return null;let t=e.querySelector(
".mathsvg-repair-bar");return t||(t=document.createElement("div"),t.className="mathsvg-repair-bar",t.
innerHTML='<button type="button" class="mathsvg-repair-btn" data-math-steps-action="repair-diagram" \
title="\u307B\u304B\u306E\u672C\u6587\u3092\u5909\u3048\u305A\u3001\u3053\u306E\u56F3\u3060\u3051\u3092\u4FEE\u6B63\u3057\u307E\u3059"><i class="fas fa-screwdriver-wrench" aria-hidden="true"></i><span>\u3053\u306E\u56F3\u3092\
\u4FEE\u6B63</span></button>',e.appendChild(t)),t}l(ensureMathSvgRepairBar,"ensureMathSvgRepairBar");
function svgElementToDataUri(e){if(!e)return"";const t=e.querySelector("img");if(t&&(t.currentSrc||t.
src))return t.currentSrc||t.src;const n=e.tagName&&e.tagName.toLowerCase()==="svg"?e:e.querySelector(
"svg");if(!n)return"";try{let i=new XMLSerializer().serializeToString(n);return i=i.replace(/<svg\b([^>]*)>/i,
(a,o)=>{let r=o;return/\sxmlns\s*=/i.test(r)||(r=` xmlns="http://www.w3.org/2000/svg"${r}`),/\bxlink:/i.
test(i)&&!/\sxmlns:xlink\s*=/i.test(r)&&(r=` xmlns:xlink="http://www.w3.org/1999/xlink"${r}`),`<svg${r}\
>`}),`data:image/svg+xml;charset=utf-8,${encodeURIComponent(i)}`}catch{return""}}l(svgElementToDataUri,
"svgElementToDataUri");function requestMathStepsRepairDiagram(e,t,n,i){const a=i&&typeof i.onDone=="\
function"?i.onDone:null,o=getMathStepsRootState(e),r=mathStepsRootTargets(e);if(!o||!r){a&&a(!1,"");
return}if(!r.message_id){showToast("\u56DE\u7B54\u304C\u4FDD\u5B58\u3055\u308C\u305F\u5F8C\u306B\u56F3\u3092\u4FEE\u6B63\u3067\u304D\u307E\u3059",
"info",!1),a&&a(!1,"");return}if(o.streaming){showToast("\u56DE\u7B54\u306E\u751F\u6210\u304C\u7D42\u308F\u3063\u3066\u304B\u3089\u56F3\u3092\u4FEE\u6B63\u3067\u304D\u307E\u3059",
"info",!1),a&&a(!1,"");return}const c=t?t.closest(".math-steps-all-item[data-step-index]"):null,d=i&&
typeof i.displayIdx=="number"?clampMathStepsIndex(i.displayIdx,o.steps.length-1):c?clampMathStepsIndex(
c.getAttribute("data-step-index"),o.steps.length-1):o.current,u=!!(i&&i.isAllMode||c),m=o.steps[d];if(!m){
a&&a(!1,"");return}const g=c||e.querySelector(".math-steps-body")||e,b=Array.from(g.querySelectorAll(
".mathsvg-render")),y=i&&typeof i.diagramIndex=="number"&&i.diagramIndex>=0?i.diagramIndex:Math.max(
0,b.indexOf(t));n&&(n.dataset.busy="1",n.disabled=!0,n.innerHTML='<i class="fas fa-circle-notch fa-s\
pin" aria-hidden="true"></i><span>\u56F3\u3092\u4FEE\u6B63\u3057\u3066\u3044\u307E\u3059\u2026</span>'),
mathStepsStatus(e,"\u3053\u306E\u56F3\u3060\u3051\u3092\u4FEE\u6B63\u3057\u3066\u3044\u307E\u3059\u2026"),
apiFetch(MATH_STEPS_REPAIR_DIAGRAM_ROUTE,{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({message_id:r.message_id,step_index:m.sourceIndex,part_index:m.partIndex!==null&&
m.partIndex!==void 0?m.partIndex:null,diagram_index:y})}).then(async v=>{const k=await v.json().catch(
()=>({}));if(!v.ok||!k||k.status!=="ok"||!k.updated_body)throw new Error((k&&k.error,"\u56F3\u3092\u4FEE\u6B63\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F"));
const _=String(m.sourceIndex);if(k.target==="expanded"&&k.math_steps_state&&k.math_steps_state.expanded)
o.expanded=Object.assign({},o.expanded,normalizeMathStepsExpanded(k.math_steps_state.expanded)),o.steps=
buildMathStepsDisplaySteps(o.originalSteps,o.expanded);else if(k.target==="simplified")o.simplified=
Object.assign({},o.simplified,{[_]:k.updated_body});else{const L=o.originalSteps.find(B=>B.index===m.
sourceIndex);L&&(L.body=k.updated_body),o.steps=buildMathStepsDisplaySteps(o.originalSteps,o.expanded);
const F=o.originalSteps.map(B=>`## \u30B9\u30C6\u30C3\u30D7 ${B.number||B.index+1}${B.title?` ${B.title}`:
""}
${B.body}`).join(`

`);if(mathStepsTextByRoot.set(e,F),typeof messageStore=="object"&&messageStore&&r.message_id&&(messageStore[r.
message_id]=F,messageStore[String(r.message_id)]=F),typeof allMessages!="undefined"&&Array.isArray(allMessages)&&
r.message_id){const B=allMessages.find(N=>N&&String(N.id)===String(r.message_id));B&&(B.content=F)}}
closeAllMathSvgRepairBars(),mathStepsStatus(e,"\u56F3\u3092\u4FEE\u6B63\u3057\u307E\u3057\u305F"),showToast(
"\u56F3\u3092\u4FEE\u6B63\u3057\u307E\u3057\u305F","success",!1),paintMathStepsRoot(e,{direction:"fa\
de"});let C="";try{const L=u?e.querySelector(`.math-steps-all-item[data-step-index="${d}"]`):e.querySelector(
".math-steps-body")||e,B=(L?Array.from(L.querySelectorAll(".mathsvg-render")):[])[y]||null;B&&(C=svgElementToDataUri(
B))}catch{}a&&a(!0,C)}).catch(v=>{mathStepsStatus(e,""),showToast(v&&v.message?v.message:"\u56F3\u3092\u4FEE\u6B63\u3067\u304D\u307E\u305B\u3093\u3067\
\u3057\u305F","error",!0),n&&(delete n.dataset.busy,n.disabled=!1,n.innerHTML='<i class="fas fa-scre\
wdriver-wrench" aria-hidden="true"></i><span>\u3053\u306E\u56F3\u3092\u4FEE\u6B63</span>'),a&&a(!1,"")})}
l(requestMathStepsRepairDiagram,"requestMathStepsRepairDiagram"),window.requestMathStepsRepairDiagram=
requestMathStepsRepairDiagram;function initMathStepsContextAndRepair(){document.addEventListener("cl\
ick",B=>{try{const N=B&&B.target;if(!N||!N.closest||N.closest(".mathsvg-repair-bar"))return;const P=N.
closest(".math-steps .mathsvg-render");if(P){const T=svgElementToDataUri(P);if(T&&typeof openViewerWithItems==
"function"){B.preventDefault();const A=P.closest(".math-steps"),O=A?getMathStepsRootState(A):null,D=P.
closest(".math-steps-all-item[data-step-index]"),H=D&&O?clampMathStepsIndex(D.getAttribute("data-ste\
p-index"),O.steps.length-1):O?O.current:0,R=D||A&&A.querySelector(".math-steps-body")||A,G=R?Array.from(
R.querySelectorAll(".mathsvg-render")):[],V=Math.max(0,G.indexOf(P)),W=!!D;openViewerWithItems([{url:T,
filename:"diagram.svg",element:P.querySelector("img")||P,isSvg:!0,onRepair:A?(X,ae)=>requestMathStepsRepairDiagram(
A,P,X,{onDone:ae,displayIdx:H,diagramIndex:V,isAllMode:W}):null}],0)}return}const I=N.closest(".svg-\
render-box");if(I){const T=svgElementToDataUri(I);T&&typeof openViewerWithItems=="function"&&(B.preventDefault(),
openViewerWithItems([{url:T,filename:"diagram.svg",element:I.querySelector("img")||I,isSvg:!0}],0));
return}closeAllMathSvgRepairBars()}catch(N){console.error(N)}});const e=typeof get=="function"?get("\
clear-math-step-context-btn"):document.getElementById("clear-math-step-context-btn");e&&e.addEventListener(
"click",B=>{B.preventDefault(),clearMathStepContext()});const t=typeof get=="function"?get("math-ste\
p-context-jump"):document.getElementById("math-step-context-jump");t&&t.addEventListener("click",B=>{
if(B.preventDefault(),activeMathStepContext&&activeMathStepContext.root&&typeof window.scrollMathStepsBubbleTop==
"function")try{window.scrollMathStepsBubbleTop(activeMathStepContext.root)}catch{}});let n=null,i=0,
a=0,o=null,r=0;const c=350,d=280,u=l(()=>{o&&(clearTimeout(o),o=null),i=0,n=null},"clearBodyTap");let m=null,
g=0,b=0,y=null,v=null;const k=400,_=300,C=380,L=24,F=l(()=>{y&&(clearTimeout(y),y=null),g=0,m=null},
"clearTwoFingerTap");document.addEventListener("touchstart",B=>{try{const N=B&&B.touches?B.touches:null;
if(!N||N.length===0)return;const P=typeof performance!="undefined"?performance.now():Date.now();if(N.
length===1){const I=B.target;if(!I||!I.closest){v=null;return}if(I.closest("button, a, summary, inpu\
t, textarea, select, [data-math-steps-action], .math-steps-all-item")){v=null,F();return}const T=I.closest(
".math-steps-body"),A=T?T.closest(".math-steps"):null;if(!T||!A){v=null;return}const O=N[0];v={root:A,
startedAt:P,maxTouches:1,moved:!1,starts:{[O.identifier]:{x:O.clientX,y:O.clientY}},midX:O.clientX,midY:O.
clientY}}else if(N.length===2){const I=B.target,T=I&&I.closest?I.closest(".math-steps-body"):null,A=T?
T.closest(".math-steps"):v?v.root:null;if(!A){v=null;return}if(I&&I.closest&&I.closest("button, a, s\
ummary, input, textarea, select, [data-math-steps-action], .math-steps-all-item")){v=null,F();return}
const O=N[0],D=N[1];!v||v.root!==A?v={root:A,startedAt:P,maxTouches:2,moved:!1,starts:{[O.identifier]:{
x:O.clientX,y:O.clientY},[D.identifier]:{x:D.clientX,y:D.clientY}},midX:(O.clientX+D.clientX)/2,midY:(O.
clientY+D.clientY)/2}:(v.maxTouches=Math.max(v.maxTouches,2),v.starts[O.identifier]||(v.starts[O.identifier]=
{x:O.clientX,y:O.clientY}),v.starts[D.identifier]||(v.starts[D.identifier]={x:D.clientX,y:D.clientY}),
v.midX=(O.clientX+D.clientX)/2,v.midY=(O.clientY+D.clientY)/2),u(),r=P+450}else N.length>=3&&(v&&(v.
maxTouches=N.length),F())}catch(N){console.error(N)}},{passive:!0}),document.addEventListener("touch\
move",B=>{if(!v||v.moved)return;const N=B&&B.touches?B.touches:null;if(N)for(let P=0;P<N.length;P+=1){
const I=N[P],T=v.starts[I.identifier];if(T&&Math.hypot(I.clientX-T.x,I.clientY-T.y)>L){v.moved=!0;break}}},
{passive:!0}),document.addEventListener("touchcancel",()=>{v=null},{passive:!0}),document.addEventListener(
"touchend",B=>{try{if(!v)return;const N=B&&B.touches?B.touches:null;if(N&&N.length>0)return;const P=v;
v=null;const I=typeof performance!="undefined"?performance.now():Date.now();if(P.maxTouches!==2||P.moved||
I-P.startedAt>C)return;try{const A=window.getSelection?window.getSelection():null;if(A&&String(A.toString()||
"").trim()){F();return}}catch{}u(),r=I+450;const T=P.root;if(m===T&&I-b<=k?g+=1:(F(),m=T,g=1),b=I,y&&
(clearTimeout(y),y=null),g===2){const A=T,O=P.midX,D=P.midY;y=setTimeout(()=>{y=null,g=0,m=null;const H=getMathStepsRootState(
A);if(!H||H.showAll||H.streaming)return;const R=A.querySelector(".math-steps-why");!R||R.disabled||R.
dataset.busy==="1"||requestMathStepsSimplify(A,R,{mode:"why",fromTap:!0,clientX:O,clientY:D})},_)}else if(g>=
3){const A=T,O=P.midX,D=P.midY;F();const H=getMathStepsRootState(A);if(!H||H.streaming)return;const R=A.
querySelector(".math-steps-why");if(R&&(R.disabled||R.dataset.busy==="1"))return;requestMathStepsSimplify(
A,R,{mode:"why",allSteps:!0,fromTap:!0,clientX:O,clientY:D})}}catch(N){console.error(N)}},{passive:!0}),
document.addEventListener("click",B=>{try{if((typeof performance!="undefined"?performance.now():Date.
now())<r){u();return}const P=B&&B.target;if(!P||!P.closest)return;if(P.closest("button, a, summary, \
input, textarea, select, [data-math-steps-action], .math-steps-all-item")){u();return}const I=P.closest(
".math-steps-body"),T=I?I.closest(".math-steps"):null;if(!I||!T){u();return}try{const O=window.getSelection?
window.getSelection():null;if(O&&String(O.toString()||"").trim()){u();return}}catch{}const A=typeof performance!=
"undefined"?performance.now():Date.now();if(n===T&&A-a<=c?i+=1:(u(),n=T,i=1),a=A,o&&(clearTimeout(o),
o=null),i===2){const O=T,D=typeof B.clientX=="number"?B.clientX:null,H=typeof B.clientY=="number"?B.
clientY:null;o=setTimeout(()=>{o=null,i=0,n=null;const R=getMathStepsRootState(O);if(!R||R.showAll||
R.streaming)return;const G=O.querySelector(".math-steps-simplify");!G||G.disabled||G.dataset.busy===
"1"||requestMathStepsSimplify(O,G,{fromTap:!0,clientX:D,clientY:H})},d)}else if(i>=3){const O=T,D=typeof B.
clientX=="number"?B.clientX:null,H=typeof B.clientY=="number"?B.clientY:null;u();const R=getMathStepsRootState(
O);if(!R||R.streaming)return;const G=O.querySelector(".math-steps-simplify");if(G&&(G.disabled||G.dataset.
busy==="1"))return;requestMathStepsSimplify(O,G,{allSteps:!0,fromTap:!0,clientX:D,clientY:H})}}catch(N){
console.error(N)}})}l(initMathStepsContextAndRepair,"initMathStepsContextAndRepair"),window.initMathStepsContextAndRepair=
initMathStepsContextAndRepair,document.addEventListener("DOMContentLoaded",()=>{try{initMathStepsContextAndRepair()}catch(e){
console.error("math steps context/repair init failed",e)}},{once:!0});function getMhtmlPreviewServerUrl(e){
if(!e)return"";try{const t=new URL(String(e),window.location.origin);if(t.origin!==window.location.origin)
return"";if(t.pathname.startsWith("/files/preview/"))return t.pathname+t.search;if(t.pathname.startsWith(
"/files/")&&!t.pathname.startsWith("/files/thumb/"))return"/files/preview/"+t.pathname.slice(7)+t.search}catch{}
return""}l(getMhtmlPreviewServerUrl,"getMhtmlPreviewServerUrl");function decodeMhtmlQuotedPrintable(e){
const t=String(e||"").replace(/=\r?\n/g,""),n=[];for(let i=0;i<t.length;i++)t[i]==="="&&i+2<t.length&&
/^[0-9a-fA-F]{2}$/.test(t.slice(i+1,i+3))?(n.push(parseInt(t.slice(i+1,i+3),16)),i+=2):n.push(t.charCodeAt(
i)&255);return new Uint8Array(n)}l(decodeMhtmlQuotedPrintable,"decodeMhtmlQuotedPrintable");function decodeMhtmlBase64(e){
const t=String(e||"").replace(/\s+/g,""),n=atob(t),i=new Uint8Array(n.length);for(let a=0;a<n.length;a++)
i[a]=n.charCodeAt(a);return i}l(decodeMhtmlBase64,"decodeMhtmlBase64");function decodeMhtmlBytes(e,t){
const n=String(t||"").trim().toLowerCase()||"utf-8";try{return new TextDecoder(n).decode(e)}catch{return new TextDecoder(
"utf-8").decode(e)}}l(decodeMhtmlBytes,"decodeMhtmlBytes");function splitMimePart(e){const t=String(
e||""),n=t.indexOf(`\r
\r
`),i=t.indexOf(`

`);let a=-1,o=0;n>=0&&(i<0||n<i)?(a=n,o=4):i>=0&&(a=i,o=2);const r=a>=0?t.slice(0,a):"",c=a>=0?t.slice(
a+o):t,d={};return r.replace(/\r?\n[ \t]+/g," ").split(/\r?\n/).forEach(m=>{const g=m.indexOf(":");if(g>
0){const b=m.slice(0,g).trim().toLowerCase(),y=m.slice(g+1).trim();d[b]=y}}),{headers:d,body:c}}l(splitMimePart,
"splitMimePart");function getMimeHeaderParam(e,t){const n=new RegExp(`(?:^|;)\\s*${t}\\s*=\\s*(?:"([^"\
]*)"|([^;\\s]*))`,"i"),i=String(e||"").match(n);return i?(i[1]!==void 0?i[1]:i[2]||"").trim():""}l(getMimeHeaderParam,
"getMimeHeaderParam");function collectLocalMhtmlParts(e,t,n,i=300,a=0){if(n.length>=i||a>8)return;const o=e["\
content-type"]||"",r=getMimeHeaderParam(o,"boundary");if(/^multipart\//i.test(o)&&r){const c=`--${r}`,
d=t.split(c);for(let u=1;u<d.length&&n.length<i;u++){const m=d[u];if(m.startsWith("--"))break;const g=m.
replace(/^\r?\n/,""),b=splitMimePart(g);collectLocalMhtmlParts(b.headers,b.body,n,i,a+1)}return}n.push(
{headers:e,body:t})}l(collectLocalMhtmlParts,"collectLocalMhtmlParts");function buildLocalMhtmlPreviewHtml(e){
const t=new TextDecoder("iso-8859-1").decode(e),n=splitMimePart(t),i=[];collectLocalMhtmlParts(n.headers,
n.body,i);let a="",o="";const r=new Map;let c=0;const d=15*1024*1024;for(const y of i){const v=y.headers["\
content-type"]||"text/plain",k=v.split(";")[0].trim().toLowerCase()||"text/plain",_=(y.headers["cont\
ent-transfer-encoding"]||"").trim().toLowerCase(),C=getMimeHeaderParam(v,"charset");let L;try{_==="b\
ase64"?L=decodeMhtmlBase64(y.body):_==="quoted-printable"?L=decodeMhtmlQuotedPrintable(y.body):L=new TextEncoder().
encode(y.body)}catch{continue}if(k==="text/html"&&!a)a=decodeMhtmlBytes(L,C);else if(k==="text/plain"&&
!o)o=decodeMhtmlBytes(L,C);else if(/^(image|font|audio|video)\//.test(k)||k==="text/css"){if(L.length>
5*1024*1024||c+L.length>d)continue;c+=L.length;const F={ctype:k,payload:L,charset:C},B=(y.headers["c\
ontent-id"]||"").trim().replace(/^<|>$/g,"").toLowerCase(),N=(y.headers["content-location"]||"").trim();
B&&r.set(`cid:${B}`,F),N&&(r.set(N,F),r.set(N.split("#")[0].split("?")[0],F))}}const u=l(y=>{if(!y)return"";
let v="";const k=32768;for(let _=0;_<y.payload.length;_+=k)v+=String.fromCharCode(...y.payload.subarray(
_,_+k));return`data:${y.ctype};base64,${btoa(v)}`},"toDataUri"),m=l(y=>{const v=String(y||"").trim();
return!v||v.startsWith("#")||/^data:/i.test(v)?null:/^cid:/i.test(v)?r.get(`cid:${v.slice(4).replace(
/^<|>$/g,"").toLowerCase()}`)||null:r.get(v)||r.get(v.split("#")[0].split("?")[0])||null},"lookup");
if(!a)return`<!doctype html><html><head><meta charset="utf-8"><meta name="referrer" content="no-refe\
rrer"><style>body{margin:0;padding:16px;font:13px/1.6 ui-monospace,monospace;background:#fff;color:#\
0f172a}pre{white-space:pre-wrap;word-break:break-word;margin:0}</style></head><body><pre>${escapeHtml(
o||"\u30D7\u30EC\u30D3\u30E5\u30FC\u53EF\u80FD\u306A\u672C\u6587\u304C\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002")}\
</pre></body></html>`;const b=new DOMParser().parseFromString(a,"text/html");if(b.querySelectorAll("\
script,iframe,frame,frameset,object,embed,applet,base,noscript").forEach(y=>y.remove()),b.querySelectorAll(
"meta[http-equiv]").forEach(y=>{const v=(y.getAttribute("http-equiv")||"").trim().toLowerCase();["re\
fresh","content-security-policy","set-cookie"].includes(v)&&y.remove()}),b.querySelectorAll("link").
forEach(y=>{if((y.getAttribute("rel")||"").toLowerCase().includes("stylesheet")){const k=m(y.getAttribute(
"href")||"");if(k&&k.ctype==="text/css"){const _=b.createElement("style");_.textContent=decodeMhtmlBytes(
k.payload,k.charset),y.replaceWith(_);return}}y.remove()}),b.querySelectorAll("*").forEach(y=>{Array.
from(y.attributes).forEach(v=>{const k=v.name.toLowerCase();if(k.startsWith("on")||k==="srcdoc"||k===
"formaction"){y.removeAttribute(v.name);return}const _=v.value||"";if(k==="src"||k==="poster"||k==="\
background"){if(/^\s*(javascript|vbscript):/i.test(_))y.removeAttribute(v.name);else if(!/^data:/i.test(
_)){const C=m(_);C&&C.ctype!=="text/css"?y.setAttribute(v.name,u(C)):["IMG","SOURCE","AUDIO","VIDEO"].
includes(y.tagName)&&y.removeAttribute(v.name)}}else k==="href"&&/^\s*(javascript|vbscript):/i.test(
_)&&y.setAttribute(v.name,"#")})}),b.head){const y=b.createElement("meta");y.setAttribute("http-equi\
v","Content-Security-Policy"),y.setAttribute("content","default-src 'none'; img-src data:; style-src\
 'unsafe-inline' data:; font-src data:; media-src data:; base-uri 'none'; form-action 'none';"),b.head.
insertBefore(y,b.head.firstChild)}return"<!doctype html>"+(b.documentElement?b.documentElement.outerHTML:
"")}l(buildLocalMhtmlPreviewHtml,"buildLocalMhtmlPreviewHtml");function buildFileViewerFallback(e){const t=document.
createElement("div");t.className="fallback",t.appendChild(document.createTextNode("\u3053\u306E\u5F62\u5F0F\u306F\u30D7\u30EC\u30D3\u30E5\u30FC\u3067\u304D\u307E\u305B\u3093\u3002"));
const n=document.createElement("div");n.className="mt-3 flex justify-center gap-2";const i=document.
createElement("a");i.href=String(e),i.download="",i.className="px-3 py-1 bg-gray-800 text-white roun\
ded text-xs border border-gray-700",i.textContent="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9";const a=document.
createElement("a");return a.href=String(e),a.target="_blank",a.rel="noopener noreferrer",a.className=
i.className,a.textContent="\u65B0\u3057\u3044\u30BF\u30D6\u3067\u958B\u304F",n.append(i,a),t.appendChild(
n),t}l(buildFileViewerFallback,"buildFileViewerFallback");function findMathStepsSafeInlinePrefix(e){
const t=String(e||"");if(!t)return"";const n=t.trim();if(!n||/^\s{0,3}#{1,6}(?:\s|$)/.test(t)||/^\s{0,3}#+$/.
test(t)||/^\s{0,3}(?:`{1,}|~{1,})/.test(t)||/^\$\$|^\\\[|^\$?$|^\\$/.test(n)||n.startsWith("|"))return"";
let i=!1,a=0,o=!1,r=!1,c=0,d=0,u=0;const m=t.length;for(;u<m;){const g=t[u];if(!i&&g==="\\"&&u+1<m){
const b=t[u+1];if(!o&&b==="("){r=!0,u+=2;continue}if(r&&b===")"){r=!1,u+=2,!o&&c%2===0&&(d=u);continue}
u+=2;continue}if(!o&&!r&&g==="`"){let b=u;for(;b<m&&t[b]==="`";)b+=1;const y=b-u;i?y===a&&(i=!1,a=0,
c%2===0&&(d=b)):(i=!0,a=y),u=b;continue}if(!i&&!r&&g==="$"){if(u+1<m&&t[u+1]==="$")break;o=!o,u+=1,!o&&
c%2===0&&(d=u);continue}if(!i&&!o&&!r&&g==="*"&&u+1<m&&t[u+1]==="*"){c+=1,u+=2,c%2===0&&(d=u);continue}
!i&&!o&&!r&&c%2===0&&"\u3002\u3001\uFF01\uFF1F.!?)\uFF09\u300D\u300F\u3011".includes(g)&&(d=u+1),u+=
1}return!i&&!o&&!r&&c%2===0,d>0?t.slice(0,d):""}l(findMathStepsSafeInlinePrefix,"findMathStepsSafeIn\
linePrefix");function extractCompletedMathStepsStreamText(e){const t=String(e||"").replace(/\r\n?/g,
`
`);if(!t)return{completedText:"",pendingKind:"",hasPending:!1};const n=t.endsWith(`
`),i=t.split(`
`),a=n?"":i.pop()||"";n&&i.length&&i[i.length-1]===""&&i.pop();const o=[];let r=null,c=[],d=null,u=[],
m="";for(const y of i){if(r){c.push(y);const _=y.trim();_.length>=r.marker.length&&_[0]===r.marker[0]&&
/^(`+|~+)$/.test(_)&&(o.push(...c),r=null,c=[]);continue}if(d){u.push(y);const _=y.trim();(d==="$$"&&
(_==="$$"||_.endsWith("$$"))||d==="\\["&&(_==="\\]"||_.endsWith("\\]")))&&(o.push(...u),d=null,u=[]);
continue}const v=y.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);if(v&&!(v[1][0]==="`"&&v[2].includes("`"))){const _=String(
v[2]||"").trim().split(/\s+/)[0].toLowerCase();r={marker:v[1],lang:_},c=[y];continue}const k=y.trim();
if(k==="$$"||k.startsWith("$$")&&!k.slice(2).includes("$$")){d="$$",u=[y];continue}if(k==="\\["||k.startsWith(
"\\[")&&!k.includes("\\]")){d="\\[",u=[y];continue}o.push(y)}if(r){const y=r.lang||"";y==="mathsvg"?
m="mathsvg":y==="mathcalc"||y==="math-calc"||y==="math_calc"?m="mathcalc":m="code"}else if(d)m="math";else if(a.
trim()){const y=a.trim(),k=o.length>0&&o[o.length-1].trim().startsWith("|")&&!o[o.length-1].trim().match(
/^\|[\s:-]+\|$/)?"":findMathStepsSafeInlinePrefix(a);if(k)o.push(k),k.length<a.length&&(m="text");else if(/^\s{0,3}#{1,6}/.
test(a))m="heading";else if(/^\s{0,3}(?:`{1,}|~{1,})/.test(a)){const _=y.toLowerCase();_.includes("m\
athsvg")?m="mathsvg":_.includes("mathcalc")||_.includes("math-calc")||_.includes("math_calc")?m="mat\
hcalc":m="code"}else y.startsWith("$")||y.startsWith("\\[")?m="math":y.startsWith("|")?m="table":m="\
text"}for(;o.length;){const y=o[o.length-1].trim();if(!y){o.pop();continue}if(y.startsWith("|")&&(o.
length<2||!o[o.length-2].trim().startsWith("|"))){o.pop(),m||(m="table");continue}if(typeof MATH_STEPS_SUBHEADING_RE!=
"undefined"&&MATH_STEPS_SUBHEADING_RE.test(y)&&typeof classifyMathStepSectionHeading=="function"){const v=y.
match(MATH_STEPS_SUBHEADING_RE);if(v&&classifyMathStepSectionHeading(v[1])){o.pop(),m||(m="heading");
continue}}break}const g=o.join(`
`).trim(),b=!!m||g.length<t.trim().length;return{completedText:g,pendingKind:m,hasPending:b}}l(extractCompletedMathStepsStreamText,
"extractCompletedMathStepsStreamText"),window.extractCompletedMathStepsStreamText=extractCompletedMathStepsStreamText;
function buildMathStepsPendingPlaceholderHtml(e){const n={mathsvg:"\u56F3\u3092\u63CF\u3044\u3066\u3044\u307E\u3059\u2026",
mathcalc:"\u7B46\u7B97\u3092\u7D44\u307F\u7ACB\u3066\u3066\u3044\u307E\u3059\u2026",math:"\u6570\u5F0F\u3092\u6574\u3048\u3066\u3044\u307E\u3059\u2026",
table:"\u8868\u3092\u6574\u3048\u3066\u3044\u307E\u3059\u2026",code:"\u30D6\u30ED\u30C3\u30AF\u3092\u4F5C\u6210\u3057\u3066\u3044\u307E\u3059\u2026"}[e]||
"";return n?`<div class="math-steps-stream-pending" role="status" aria-live="polite"><span class="ma\
th-steps-stream-pending-dot" aria-hidden="true"></span><span>${escapeHtml(n)}</span></div>`:""}l(buildMathStepsPendingPlaceholderHtml,
"buildMathStepsPendingPlaceholderHtml"),window.buildMathStepsPendingPlaceholderHtml=buildMathStepsPendingPlaceholderHtml;
function mathStepsRootTargets(e){if(!e)return null;const t=e.getAttribute("data-message-id"),n=e.getAttribute(
"data-job-id");return t&&/^\d+$/.test(String(t))?{message_id:Number(t)}:n?{job_id:String(n)}:null}l(
mathStepsRootTargets,"mathStepsRootTargets");function postMathStepsProgress(e,t=0){const n=getMathStepsRootState(
e),i=mathStepsRootTargets(e);if(!n||!i)return;if(mathStepsProgressInFlight.has(e)){mathStepsProgressPending.
add(e);return}mathStepsProgressPending.delete(e);const a=Object.assign({},i,{current:n.current,max_reached:n.
maxReached});return mathStepsProgressInFlight.add(e),apiFetch(MATH_STEPS_PROGRESS_ROUTE,{method:"POS\
T",headers:{"Content-Type":"application/json"},body:JSON.stringify(a)}).then(o=>{if(!(o&&o.ok))throw new Error(
`progress ${o?o.status:"failed"}`)}).catch(()=>{t<4&&window.setTimeout(()=>postMathStepsProgress(e,t+
1),1200*(t+1))}).finally(()=>{mathStepsProgressInFlight.delete(e),mathStepsProgressPending.has(e)&&(mathStepsProgressPending.
delete(e),postMathStepsProgress(e,0))})}l(postMathStepsProgress,"postMathStepsProgress");function bindMathStepsMessageId(e,t){
if(!(!e||t===void 0||t===null))return e.setAttribute("data-message-id",String(t)),postMathStepsProgress(
e)}l(bindMathStepsMessageId,"bindMathStepsMessageId"),window.bindMathStepsMessageId=bindMathStepsMessageId;
function scheduleMathStepsProgress(e){if(!e)return;const t=mathStepsProgressTimers.get(e);t&&window.
clearTimeout(t),mathStepsProgressTimers.set(e,window.setTimeout(()=>{mathStepsProgressTimers.delete(
e),postMathStepsProgress(e)},450))}l(scheduleMathStepsProgress,"scheduleMathStepsProgress");function forgetMathStepsVariants(e,t){
const n=mathStepsRootTargets(e),i=getMathStepsRootState(e);!n||!i||apiFetch(MATH_STEPS_PROGRESS_ROUTE,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(Object.assign({},n,{current:i.
current,max_reached:i.maxReached,remove_simplified:[t],remove_expanded:[t]}))}).catch(()=>{})}l(forgetMathStepsVariants,
"forgetMathStepsVariants");function mathStepsSimplifyErrorMessage(e,t,n="simplify"){const i=n==="why",
a=t&&typeof t.error=="string"?t.error:"";return a==="too_many_steps"?"\u3053\u308C\u4EE5\u4E0A\u30B9\u30C6\u30C3\u30D7\u3092\u5897\u3084\u305B\u307E\u305B\u3093":
a==="simplified_limit_reached"?i?"\u7406\u7531\u306E\u8FFD\u52A0\u306E\u6587\u5B57\u6570\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
"\u3084\u3055\u3057\u3044\u8AAC\u660E\u306E\u6587\u5B57\u6570\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
a==="message_has_no_content"?i?"\u56DE\u7B54\u304C\u4FDD\u5B58\u3055\u308C\u305F\u5F8C\u306B\u300C\u306A\u305C\u304B\u300D\u3092\u4F7F\u3048\u307E\u3059":
"\u56DE\u7B54\u304C\u4FDD\u5B58\u3055\u308C\u305F\u5F8C\u306B\u300C\u3082\u3063\u3068\u3084\u3055\u3057\u304F\u300D\u3092\u4F7F\u3048\u307E\u3059":
a==="message_not_found"?"\u5BFE\u8C61\u306E\u56DE\u7B54\u304C\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u304B\u3089\u8A66\u3057\u3066\u304F\u3060\u3055\u3044":
a==="empty_result"?i?"\u5143\u306E\u8AAC\u660E\u3068\u540C\u3058\u5185\u5BB9\u306B\u306A\u3063\u305F\u305F\u3081\u3001\u7406\u7531\u3092\u8FFD\u52A0\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F":
"\u5143\u306E\u8AAC\u660E\u3068\u540C\u3058\u5185\u5BB9\u306B\u306A\u3063\u305F\u305F\u3081\u3001\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F":
e===409?"\u3053\u308C\u4EE5\u4E0A\u30B9\u30C6\u30C3\u30D7\u3092\u5897\u3084\u305B\u307E\u305B\u3093":
i?"\u7406\u7531\u3092\u8FFD\u52A0\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F":"\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F"}
l(mathStepsSimplifyErrorMessage,"mathStepsSimplifyErrorMessage");const mathStepsSimplifyStages=new WeakMap;
function cancelMathStepsSimplifyReveal(e){if(!e)return;const t=mathStepsSimplifyStages.get(e);t&&(t.
aborted=!0,t.finishTimer&&window.clearTimeout(t.finishTimer),t.rafId&&window.cancelAnimationFrame(t.
rafId),t.animRafId&&window.cancelAnimationFrame(t.animRafId),mathStepsSimplifyStages.delete(e));const n=e.
querySelector(".math-steps-body");if(n){n.classList.remove("is-simplifying-reveal","is-simplify-fini\
shing");const i=n.querySelector(":scope > .math-steps-simplify-stage");if(i){const a=i.querySelector(
":scope > .math-steps-simplify-old");if(a){const o=document.createDocumentFragment();for(;a.firstChild;){
const r=a.firstChild;r.nodeType===1&&r.dataset&&r.dataset.restoreProseClass==="1"&&(r.classList.add(
"math-steps-prose"),delete r.dataset.restoreProseClass),o.appendChild(r)}i.replaceWith(o)}else i.remove()}}}
l(cancelMathStepsSimplifyReveal,"cancelMathStepsSimplifyReveal"),window.cancelMathStepsSimplifyReveal=
cancelMathStepsSimplifyReveal;function computeMathStepsSimplifyFeather(e){return Math.max(64,Math.min(
128,Math.round(Math.max(76,e)*.34)))}l(computeMathStepsSimplifyFeather,"computeMathStepsSimplifyFeat\
her");function applyMathStepsSimplifyWaveVars(e){if(!e||!e.stage||!e.stage.isConnected)return;const t=Math.
max(e.oldContentH||76,e.newContentH||0,76),n=computeMathStepsSimplifyFeather(t),i=Math.max(0,Math.min(
1,e.revealP)),a=-n*.55+i*(t+n*1.1);if(e.stage.style.setProperty("--feather-px",`${n}px`),e.stage.style.
setProperty("--wave-y",`${a.toFixed(1)}px`),e.stage.style.setProperty("--pill-y",`${Math.max(10,e.pillY).
toFixed(1)}px`),e.finishing&&e.newContentH>0){const o=Math.max(e.oldContentH||76,e.newContentH,76),r=Math.
max(48,e.newContentH);if(o>r+1){const c=e.finishStartP||0,d=Math.max(0,Math.min(1,(i-c)/Math.max(.05,
1-c))),u=d*d*(3-2*d),m=o+(r-o)*u;e.stage.style.height=`${m.toFixed(1)}px`}}return{stageH:t,feather:n,
waveY:a}}l(applyMathStepsSimplifyWaveVars,"applyMathStepsSimplifyWaveVars");function completeMathStepsSimplifyStage(e,t){
if(!t||t.completed)return;t.completed=!0,t.finishTimer&&(window.clearTimeout(t.finishTimer),t.finishTimer=
null),t.animRafId&&(window.cancelAnimationFrame(t.animRafId),t.animRafId=null),mathStepsSimplifyStages.
delete(e);const n=e?e.querySelector(".math-steps-body"):null;if(n&&(n.classList.remove("is-simplifyi\
ng-reveal","is-simplify-finishing"),t.stage&&t.stage.isConnected&&t.newLayer&&t.newLayer.firstChild)){
t.newLayer.querySelectorAll(".math-steps-stream-pending").forEach(o=>{try{o.remove()}catch{}}),t.newLayer.
querySelectorAll(".math-steps-stream-block-in").forEach(o=>{o.classList.remove("math-steps-stream-bl\
ock-in"),o.style.animationDelay=""});const a=document.createDocumentFragment();for(;t.newLayer.firstChild;)
a.appendChild(t.newLayer.firstChild);t.stage.replaceWith(a)}const i=t.onFinishDone;t.onFinishDone=null,
typeof i=="function"&&i()}l(completeMathStepsSimplifyStage,"completeMathStepsSimplifyStage");function ensureMathStepsSimplifyAnimLoop(e,t){
if(!t||t.aborted||t.completed||t.animRafId||!t.stage.isConnected)return;t.lastFrameAt=0;const n=l(i=>{
if(t.animRafId=null,t.aborted||t.completed||!t.stage.isConnected)return;const a=t.lastFrameAt?Math.max(
.004,Math.min(.05,(i-t.lastFrameAt)/1e3)):.016;t.lastFrameAt=i;const o=t.targetP-t.revealP;if(Math.abs(
o)>.001){const b=t.finishing?7.5:5.5;let y=o*(1-Math.exp(-b*a));if(t.finishing){const v=a*1.45;y<v&&
(y=Math.min(o,v))}t.revealP=Math.max(0,Math.min(1,t.revealP+y))}else t.revealP=t.targetP;const r=Math.
max(t.oldContentH||76,t.newContentH||0,76),c=computeMathStepsSimplifyFeather(r),d=-c*.55+t.revealP*(r+
c*1.1),u=r-d,m=Math.max(12,Math.min(Math.round(r*.34),92));t.targetP<=0?t.targetPillY=m:(t.targetPillY=
Math.max(12,Math.min(Math.max(12,r-42),d+18)),(t.finishing||!t.allSteps&&(t.revealP>.7||u<52))&&t.stage.
classList.add("is-pill-hidden"));const g=t.targetPillY-t.pillY;if(Math.abs(g)>.25?t.pillY+=g*(1-Math.
exp(-8*a)):t.pillY=t.targetPillY,applyMathStepsSimplifyWaveVars(t),t.finishing&&t.revealP>=.996){t.revealP=
1,applyMathStepsSimplifyWaveVars(t),completeMathStepsSimplifyStage(e,t);return}(Math.abs(t.targetP-t.
revealP)>.001||Math.abs(t.targetPillY-t.pillY)>.3||t.finishing)&&(t.animRafId=window.requestAnimationFrame(
n))},"tick");t.animRafId=window.requestAnimationFrame(n)}l(ensureMathStepsSimplifyAnimLoop,"ensureMa\
thStepsSimplifyAnimLoop");function startMathStepsSimplifyReveal(e,t,n="simplify"){if(!e)return null;
cancelMathStepsSimplifyReveal(e);const i=e.querySelector(".math-steps-body");if(!i)return null;const a=n===
"why",o=typeof mathStepsReducedMotion=="function"&&mathStepsReducedMotion(),r=Math.max(76,i.offsetHeight||
0),c=document.createElement("div");c.className="math-steps-simplify-stage"+(t?" is-all":"")+(a?" is-\
why":"");const d=document.createElement("div");d.className="math-steps-simplify-old",d.setAttribute(
"aria-hidden","true");const u=[];for(;i.firstChild;){const _=i.firstChild;_.nodeType===1&&(_.classList.
contains("math-steps-tap-fx")||_.classList.contains("math-steps-tap-badge")||_.classList.contains("m\
ath-steps-tap-ripple"))?(u.push(_),i.removeChild(_)):(_.nodeType===1&&_.classList.contains("math-ste\
ps-prose")&&(_.classList.remove("math-steps-prose"),_.dataset.restoreProseClass="1"),d.appendChild(_))}
const m=document.createElement("div");m.className="math-steps-simplify-new";const g=document.createElement(
"div");g.className="math-steps-simplify-status-float";const b=a?"fa-circle-question":"fa-wand-magic-\
sparkles",y=a?t?"\u5168\u30B9\u30C6\u30C3\u30D7\u306B\u7406\u7531\u3092\u8FFD\u52A0\u3057\u3066\u3044\u307E\u3059\u2026":
"\u7406\u7531\u3092\u8FFD\u52A0\u3057\u3066\u3044\u307E\u3059\u2026":t?"\u5168\u30B9\u30C6\u30C3\u30D7\u3092\u3084\u3055\u3057\u304F\u3057\u3066\u3044\u307E\u3059\u2026":
"\u3084\u3055\u3057\u304F\u3057\u3066\u3044\u307E\u3059\u2026";g.innerHTML=`<div class="math-steps-s\
implify-pill"><i class="fas ${b}" aria-hidden="true"></i><span class="math-steps-simplify-pill-text"\
>${y}</span></div>`,c.appendChild(d),c.appendChild(m),c.appendChild(g),i.appendChild(c),u.forEach(_=>i.
appendChild(_)),i.classList.add("is-simplifying-reveal");const v=Math.max(12,Math.min(Math.round(r*.34),
92)),k={stage:c,oldLayer:d,newLayer:m,statusFloat:g,pillText:g.querySelector(".math-steps-simplify-p\
ill-text"),allSteps:!!t,mode:a?"why":"simplify",reduced:o,oldContentH:r,newContentH:0,revealP:0,targetP:0,
pillY:v,targetPillY:v,lastRenderedMd:"",lastRenderedBody:"",lastPendingKind:"",lastBlockCount:0,finishStartP:0,
startedAt:Date.now(),lastFrameAt:0,finishTimer:null,rafId:null,animRafId:null,finishing:!1,completed:!1,
onFinishDone:null,aborted:!1};if(applyMathStepsSimplifyWaveVars(k),mathStepsSimplifyStages.set(e,k),
o)c.classList.add("is-blurred");else{try{c.offsetHeight}catch{}k.rafId=window.requestAnimationFrame(
()=>{k.rafId=null,!k.aborted&&c.isConnected&&c.classList.add("is-blurred")})}return k}l(startMathStepsSimplifyReveal,
"startMathStepsSimplifyReveal");function extractMathStepsSimplifyPreview(e){const t=extractCompletedMathStepsStreamText(
e);if(!t.completedText)return{body:"",title:"",partCount:0,pendingKind:t.pendingKind};const n=parseMathSteps(
t.completedText);if(n.steps.length){const a=n.steps.length>=2?"":t.pendingKind;return{body:n.steps[0].
body||"",title:n.steps[0].title||"",partCount:n.steps.length,pendingKind:a}}const i=t.completedText.
replace(/^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*\d+[^\n]*\n?/i,"").trim();return!i||/^\s{0,3}#{1,6}\s*(?:ステップ|Step)/i.
test(i)?{body:"",title:"",partCount:0,pendingKind:t.pendingKind}:{body:i,title:"",partCount:1,pendingKind:t.
pendingKind}}l(extractMathStepsSimplifyPreview,"extractMathStepsSimplifyPreview");function patchMathStepsSimplifyNewLayer(e,t,n,i){
if(!e||!e.newLayer)return;const a=String(t||"").trim(),o=String(n||""),r=`${a}
__pending__:${o}`;if(r===e.lastRenderedMd)return;const c=typeof window.normalizeMathStepSlashFractions==
"function"?window.normalizeMathStepSlashFractions(a):a,d=typeof parseMathStepSections=="function"?parseMathStepSections(
c):null,u=o?buildMathStepsPendingPlaceholderHtml(o):"",m=e.newLayer.querySelector(":scope > .math-st\
eps-prose"),g=m?m.querySelector(":scope > .math-steps-sections"):null;if(d&&d.length&&m&&g){const k={
explain:"fa-comment-dots",calc:"fa-pen",answer:"fa-check-circle"},_=Array.from(g.querySelectorAll(":\
scope > .math-steps-sec")),C=[];d.forEach((L,F)=>{const B=`${L.kind}\0${L.label}\0${L.body}`,N=_[F];
if(N&&N.dataset.secSig===B)return;const P=document.createElement("section");P.className=`math-steps-\
sec math-steps-sec-${L.kind}`,P.setAttribute("data-sec-kind",L.kind),P.dataset.secSig=B;const I=k[L.
kind]||"fa-comment-dots";if(P.innerHTML=`<div class="math-steps-sec-head"><i class="fas ${I}" aria-h\
idden="true"></i><span class="math-steps-sec-label">${escapeHtml(L.label)}</span></div><div class="m\
ath-steps-sec-body">${sanitizeMarkdownHtml(L.body)}</div>`,N){const T=new Map;N.querySelectorAll(".m\
athsvg-render[data-svg-key]").forEach(A=>{const O=A.getAttribute("data-svg-key");O&&!T.has(O)&&T.set(
O,A)}),P.querySelectorAll(".mathsvg-render[data-svg-key]").forEach(A=>{const O=T.get(A.getAttribute(
"data-svg-key"));O&&A.replaceWith(O)}),N.replaceWith(P)}else i&&!e.reduced&&P.classList.add("math-st\
eps-stream-block-in"),g.appendChild(P);C.push({el:P,body:L.body})});for(let L=_.length-1;L>=d.length;L-=
1)try{_[L].remove()}catch{}m.querySelectorAll(":scope > .math-steps-stream-pending").forEach(L=>{try{
L.remove()}catch{}}),u&&m.insertAdjacentHTML("beforeend",u),C.forEach(L=>{try{queueMessageDecorations(
L.el,L.body)}catch{}}),e.lastRenderedMd=r,e.lastRenderedBody=a,e.lastPendingKind=o,e.lastBlockCount=
m.querySelectorAll(".math-steps-sec, .math-steps-plain > *, .math-steps-sec-body > *").length;return}
if(m&&a===e.lastRenderedBody){m.querySelectorAll(":scope > .math-steps-stream-pending").forEach(k=>{
try{k.remove()}catch{}}),u&&m.insertAdjacentHTML("beforeend",u),e.lastRenderedMd=r,e.lastPendingKind=
o;return}const b=new Map;e.newLayer.querySelectorAll(".mathsvg-render[data-svg-key]").forEach(k=>{const _=k.
getAttribute("data-svg-key");_&&!b.has(_)&&b.set(_,k)});const y=e.lastBlockCount;if(e.newLayer.innerHTML=
`<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(a)}${u}\
</div>`,d&&d.length){const k=e.newLayer.querySelectorAll(".math-steps-sections > .math-steps-sec");d.
forEach((_,C)=>{k[C]&&(k[C].dataset.secSig=`${_.kind}\0${_.label}\0${_.body}`)})}e.newLayer.querySelectorAll(
".mathsvg-render[data-svg-key]").forEach(k=>{const _=b.get(k.getAttribute("data-svg-key"));_&&k.replaceWith(
_)});const v=e.newLayer.querySelectorAll(".math-steps-sec, .math-steps-plain > *, .math-steps-sec-bo\
dy > *");i&&!e.reduced&&v.forEach((k,_)=>{_>=y&&k.classList.add("math-steps-stream-block-in")}),e.lastRenderedMd=
r,e.lastRenderedBody=a,e.lastPendingKind=o,e.lastBlockCount=v.length;try{queueMessageDecorations(e.newLayer,
a)}catch{}}l(patchMathStepsSimplifyNewLayer,"patchMathStepsSimplifyNewLayer");function updateMathStepsSimplifyReveal(e,t,n,i={}){
if(!e||!t||t.aborted||t.completed||!t.stage.isConnected)return;t.pillText&&i.pillLabel&&(t.pillText.
textContent=i.pillLabel);const a=extractMathStepsSimplifyPreview(n);if(!a.body)return;patchMathStepsSimplifyNewLayer(
t,a.body,a.pendingKind,!0);const o=t.newLayer.firstElementChild,r=Math.max(0,(o?o.offsetHeight:t.newLayer.
offsetHeight)||0);r>t.newContentH&&(t.newContentH=r);const c=Math.max(t.oldContentH||76,t.newContentH,
76),d=computeMathStepsSimplifyFeather(c),u=(t.newContentH+d*.55)/(c+d*1.1),m=Math.min(.92,Math.max(.14,
u));if(t.targetP=Math.max(t.targetP,m),t.stage.classList.add("is-revealing"),t.reduced?(t.revealP=t.
targetP,applyMathStepsSimplifyWaveVars(t)):ensureMathStepsSimplifyAnimLoop(e,t),a.partCount>1){const g=e.
querySelector(".math-steps-badge");if(g){const b=t.mode==="why"?"\u7406\u7531\u3092\u8FFD\u52A0":"\u3084\u3055\
\u3057\u3044\u8AAC\u660E";g.textContent=`${b} 1/${a.partCount}+`,g.hidden=!1}}}l(updateMathStepsSimplifyReveal,
"updateMathStepsSimplifyReveal");function finishMathStepsSimplifyReveal(e,t,n,i){if(!e||!t||t.aborted||
t.completed||!t.stage.isConnected){typeof i=="function"&&i();return}if(n){patchMathStepsSimplifyNewLayer(
t,n,"",!0);const o=t.newLayer.firstElementChild,r=Math.max(0,(o?o.offsetHeight:t.newLayer.offsetHeight)||
0);r>0&&(t.newContentH=r)}const a=e.querySelector(".math-steps-body");if(t.reduced){t.onFinishDone=i,
completeMathStepsSimplifyStage(e,t);return}a&&a.classList.add("is-simplify-finishing"),t.finishStartP=
t.revealP,t.stage.classList.add("is-revealing","is-finishing","is-pill-hidden"),t.finishing=!0,t.targetP=
1,t.onFinishDone=i,ensureMathStepsSimplifyAnimLoop(e,t),t.finishTimer=window.setTimeout(()=>{t.finishTimer=
null,completeMathStepsSimplifyStage(e,t)},720)}l(finishMathStepsSimplifyReveal,"finishMathStepsSimpl\
ifyReveal");const PROMPT_CACHE_AUTO_THRESHOLD_MIN=1,PROMPT_CACHE_AUTO_THRESHOLD_MAX=1e7,PROMPT_CACHE_CONFIG_DEFAULTS=Object.
freeze({auto_enable_enabled:!1,auto_enable_threshold:1e4}),promptCacheUiState={config:{...PROMPT_CACHE_CONFIG_DEFAULTS},
loaded:!1,modalBusy:!1,initialTtl:"",totalTokens:0,suppressedThreads:new Set};function normalizePromptCacheConfig(e){
const t=e&&typeof e=="object"&&!Array.isArray(e)?e:{},n=t.auto_enable_enabled===!0||typeof t.auto_enable_enabled==
"string"&&["1","true","yes","on"].includes(t.auto_enable_enabled.trim().toLowerCase()),i=Number(t.auto_enable_threshold),
a=Number.isFinite(i)&&typeof t.auto_enable_threshold!="boolean"?Math.trunc(i):PROMPT_CACHE_CONFIG_DEFAULTS.
auto_enable_threshold,o=Math.max(PROMPT_CACHE_AUTO_THRESHOLD_MIN,Math.min(PROMPT_CACHE_AUTO_THRESHOLD_MAX,
a));return{auto_enable_enabled:n,auto_enable_threshold:o}}l(normalizePromptCacheConfig,"normalizePro\
mptCacheConfig");function getPromptCacheThreadKey(){return typeof currentThreadId!="undefined"&&currentThreadId!==
null&&currentThreadId!==""?String(currentThreadId):"__new__"}l(getPromptCacheThreadKey,"getPromptCac\
heThreadKey");function isPromptCacheSupportedForCurrentModel(){const e=get("enable-prompt-cache");return e?
!e.disabled:!1}l(isPromptCacheSupportedForCurrentModel,"isPromptCacheSupportedForCurrentModel");function markPromptCacheAutoSuppressed(){
promptCacheUiState.suppressedThreads.add(getPromptCacheThreadKey())}l(markPromptCacheAutoSuppressed,
"markPromptCacheAutoSuppressed"),window.markPromptCacheAutoSuppressed=markPromptCacheAutoSuppressed;
function clearPromptCacheAutoSuppressed(){promptCacheUiState.suppressedThreads.delete(getPromptCacheThreadKey())}
l(clearPromptCacheAutoSuppressed,"clearPromptCacheAutoSuppressed"),window.clearPromptCacheAutoSuppressed=
clearPromptCacheAutoSuppressed;function resetPromptCacheAutoStateForChat(e=!1){promptCacheUiState.totalTokens=
0,e&&promptCacheUiState.suppressedThreads.delete("__new__")}l(resetPromptCacheAutoStateForChat,"rese\
tPromptCacheAutoStateForChat"),window.resetPromptCacheAutoStateForChat=resetPromptCacheAutoStateForChat;
function evaluateAutoPromptCache(e=null){if(e!=null){const i=Number(e);promptCacheUiState.totalTokens=
Number.isFinite(i)&&i>0?Math.trunc(i):0}const t=normalizePromptCacheConfig(promptCacheUiState.config);
if(!t.auto_enable_enabled||promptCacheUiState.totalTokens<t.auto_enable_threshold)return!1;const n=get(
"enable-prompt-cache");return!n||n.checked||n.disabled||promptCacheUiState.suppressedThreads.has(getPromptCacheThreadKey())?
!1:(n.checked=!0,typeof updatePromptCacheUi=="function"&&updatePromptCacheUi(),typeof refreshMinimalOptionItems==
"function"&&refreshMinimalOptionItems(),typeof showToast=="function"&&showToast(`\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u9577\u304C ${t.
auto_enable_threshold.toLocaleString("en-US")} \u4EE5\u4E0A\u306B\u9054\u3057\u305F\u305F\u3081\u3001PromptCache \u3092\u81EA\u52D5\u3067\u6709\u52B9\u5316\u3057\u307E\u3057\u305F\u3002`,
"info",!0),!0)}l(evaluateAutoPromptCache,"evaluateAutoPromptCache"),window.evaluateAutoPromptCache=evaluateAutoPromptCache;
function onConversationTotalTokensUpdated(e){evaluateAutoPromptCache(e)}l(onConversationTotalTokensUpdated,
"onConversationTotalTokensUpdated"),window.onConversationTotalTokensUpdated=onConversationTotalTokensUpdated;
function applyPromptCacheSettings(e){!e||typeof e!="object"||(Object.prototype.hasOwnProperty.call(e,
"prompt_cache_config")&&(promptCacheUiState.config=normalizePromptCacheConfig(e.prompt_cache_config)),
promptCacheUiState.loaded=!0,evaluateAutoPromptCache())}l(applyPromptCacheSettings,"applyPromptCache\
Settings"),window.applyPromptCacheSettings=applyPromptCacheSettings;function syncPromptCacheModalUi(){
const e=get("model-select")?String(get("model-select").value||""):"",t=get("prompt-cache-modal-model");
t&&(t.textContent=e||"\u672A\u9078\u629E");const n=!!(get("enable-gemini-free-tier")&&get("enable-ge\
mini-free-tier").checked),i=isPromptCacheSupportedForCurrentModel(),a=i&&typeof getPromptCacheTtlSpec==
"function"?getPromptCacheTtlSpec(e,n):null,o=get("prompt-cache-ttl-wrap"),r=get("prompt-cache-ttl-un\
available"),c=get("prompt-cache-ttl-note");if(typeof updatePromptCacheUi=="function"&&updatePromptCacheUi(),
a&&Array.isArray(a.options)&&a.options.length>0){if(o&&o.classList.remove("hidden"),r&&r.classList.add(
"hidden"),c){const m=!!(get("enable-prompt-cache")&&get("enable-prompt-cache").checked);c.textContent=
m?"\u203B \u9078\u629E\u3057\u305F\u4FDD\u6301\u671F\u9593\u306F\u6B21\u56DE\u306E\u9001\u4FE1\u304B\u3089\u9069\u7528\u3055\u308C\u307E\u3059\u3002":
"\u203B PromptCache \u3092\u30AA\u30F3\u306B\u3059\u308B\u3068\u3001\u9078\u629E\u3057\u305F\u4FDD\u6301\u671F\u9593\u304C\u6B21\u56DE\u306E\u9001\u4FE1\u304B\u3089\u9069\u7528\u3055\u308C\u307E\u3059\u3002"}}else if(o&&
o.classList.add("hidden"),r){r.classList.remove("hidden");const m=e.trim().toLowerCase(),g=(m.startsWith(
"gemini-3")||m.startsWith("gemini-2.5"))&&!m.startsWith("gemini-4")&&!["image","tts","transcribe","l\
ive","audio","embedding","nano-banana"].some(b=>m.includes(b));i?g&&n?r.textContent="Gemini \u7121\u6599\u67A0\u3067\u306F\u660E\u793A\u7684\
\u306A\u4FDD\u6301\u671F\u9593\uFF08TTL\uFF09\u3092\u9078\u629E\u3067\u304D\u307E\u305B\u3093\uFF08\u6709\u6599\u67A0\u306B\u3059\u308B\u3068\u9078\u629E\u53EF\u80FD\u306B\u306A\u308A\u307E\u3059\uFF09\u3002":
r.textContent=`\u73FE\u5728\u306E\u30E2\u30C7\u30EB\uFF08${e||"\u672A\u9078\u629E"}\uFF09\u306F\u4FDD\u6301\u671F\u9593\u306E\u500B\u5225\u6307\u5B9A\u306B\u5BFE\u5FDC\u3057\u3066\u3044\
\u307E\u305B\u3093\uFF08\u30E2\u30C7\u30EB\u306E\u65E2\u5B9A\u5024\u304C\u9069\u7528\u3055\u308C\u307E\u3059\uFF09\u3002`:
r.textContent=`\u73FE\u5728\u306E\u30E2\u30C7\u30EB\uFF08${e||"\u672A\u9078\u629E"}\uFF09\u306F PromptCache \u306B\u5BFE\
\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093\u3002`}const d=get("prompt-cache-cfg-auto-enable"),u=get(
"prompt-cache-cfg-auto-threshold-wrap");u&&d&&u.classList.toggle("opacity-60",!d.checked)}l(syncPromptCacheModalUi,
"syncPromptCacheModalUi");function openPromptCacheModal(){const e=get("prompt-cache-modal");if(!e)return;
const t=normalizePromptCacheConfig(promptCacheUiState.config),n=get("prompt-cache-cfg-auto-enable"),
i=get("prompt-cache-cfg-auto-threshold");n&&(n.checked=t.auto_enable_enabled),i&&(i.value=String(t.auto_enable_threshold)),
syncPromptCacheModalUi();const a=get("prompt-cache-ttl");promptCacheUiState.initialTtl=a?String(a.value||
""):"";const o=get("prompt-cache-config-status");if(o&&(o.textContent=""),typeof showModal=="functio\
n"?showModal("prompt-cache-modal"):e.classList.remove("hidden"),location.pathname!=="/prompt-cache")
try{history.pushState({modal:"prompt-cache"},"","/prompt-cache")}catch{}}l(openPromptCacheModal,"ope\
nPromptCacheModal"),window.openPromptCacheModal=openPromptCacheModal;function closePromptCacheModal(e=!1,t=!1){
if(!t){const i=get("prompt-cache-ttl");i&&promptCacheUiState.initialTtl&&Array.from(i.options||[]).some(
o=>o.value===promptCacheUiState.initialTtl)&&(i.value=promptCacheUiState.initialTtl)}const n=get("pr\
ompt-cache-modal");if(n&&(typeof hideModal=="function"?hideModal("prompt-cache-modal"):n.classList.add(
"hidden")),!e&&location.pathname==="/prompt-cache")try{history.back()}catch{}}l(closePromptCacheModal,
"closePromptCacheModal"),window.closePromptCacheModal=closePromptCacheModal;async function savePromptCacheSettings(){
if(promptCacheUiState.modalBusy)return;const e=get("prompt-cache-cfg-auto-enable"),t=get("prompt-cac\
he-cfg-auto-threshold"),n=t?String(t.value||"").trim():"",i=Number(n);if(e&&e.checked&&(!n||!Number.
isFinite(i)||i<PROMPT_CACHE_AUTO_THRESHOLD_MIN)){typeof showToast=="function"&&showToast("\u3057\u304D\u3044\u5024\u306F 1 \u4EE5\u4E0A\
\u306E\u6570\u5024\u3067\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044\u3002","error",!0),t&&t.focus();
return}const a=normalizePromptCacheConfig({auto_enable_enabled:!!(e&&e.checked),auto_enable_threshold:n?
i:promptCacheUiState.config.auto_enable_threshold}),o=normalizePromptCacheConfig(promptCacheUiState.
config),r=o.auto_enable_enabled!==a.auto_enable_enabled||o.auto_enable_threshold!==a.auto_enable_threshold,
c=get("prompt-cache-ttl");if(c&&(promptCacheUiState.initialTtl=String(c.value||"")),!r){typeof updatePromptCacheUi==
"function"&&updatePromptCacheUi(),closePromptCacheModal(!1,!0),typeof showToast=="function"&&showToast(
"PromptCache \u306E\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F","success",!1);return}promptCacheUiState.
modalBusy=!0;const d=get("prompt-cache-config-save");d&&(d.disabled=!0);const u=get("prompt-cache-co\
nfig-status");u&&(u.textContent="\u4FDD\u5B58\u3057\u3066\u3044\u307E\u3059\u2026");try{if(!(await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({prompt_cache_config:a})})).ok)throw new Error("\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
promptCacheUiState.config=a,typeof userSettingsSnapshot=="object"&&userSettingsSnapshot&&(userSettingsSnapshot.
prompt_cache_config=a),clearPromptCacheAutoSuppressed(),typeof updatePromptCacheUi=="function"&&updatePromptCacheUi(),
u&&(u.textContent="\u4FDD\u5B58\u3057\u307E\u3057\u305F"),closePromptCacheModal(!1,!0),!evaluateAutoPromptCache()&&
typeof showToast=="function"&&showToast("PromptCache \u306E\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success",!1)}catch(m){u&&(u.textContent=""),typeof showToast=="function"&&showToast(m&&m.message?m.
message:"\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}finally{
promptCacheUiState.modalBusy=!1,d&&(d.disabled=!1)}}l(savePromptCacheSettings,"savePromptCacheSettin\
gs"),window.savePromptCacheSettings=savePromptCacheSettings,l((function(){const t=l(()=>{const n=get(
"prompt-cache-modal");if(!n||n.dataset.promptCacheBound==="1")return;n.dataset.promptCacheBound="1";
const i=get("prompt-cache-cfg-auto-enable");i&&i.addEventListener("change",()=>{const a=get("prompt-\
cache-cfg-auto-threshold-wrap");a&&a.classList.toggle("opacity-60",!i.checked)}),n.querySelectorAll(
"[data-prompt-cache-threshold]").forEach(a=>{a.addEventListener("click",()=>{const o=get("prompt-cac\
he-cfg-auto-threshold");o&&(o.value=a.getAttribute("data-prompt-cache-threshold")||"10000"),i&&!i.checked&&
(i.checked=!0,i.dispatchEvent(new Event("change")))})}),n.addEventListener("click",a=>{a.target===n&&
closePromptCacheModal()}),document.addEventListener("keydown",a=>{var o;a.key==="Escape"&&((o=get("p\
rompt-cache-modal"))!=null&&o.classList.contains("modal-open"))&&closePromptCacheModal()})},"init");
document.readyState==="loading"?document.addEventListener("DOMContentLoaded",t):t()}),"bindPromptCac\
heModalEvents")();function promoteMathStepsSimplifyBranch(e,t,n){if(!e||!n||!n.message||!n.branch_message_id)
return;const i=n.message,a=Number(n.branch_message_id),o=Number(n.source_message_id||e.getAttribute(
"data-message-id")||0);if(!Number.isFinite(a)||a<=0)return;if(typeof allMessages!="undefined"&&Array.
isArray(allMessages)){const u=allMessages.findIndex(m=>m&&Number(m.id)===a);u>=0?allMessages[u]=i:allMessages.
push(i)}typeof messageStore=="object"&&messageStore&&typeof i.content=="string"&&(messageStore[a]=i.
content,messageStore[String(a)]=i.content),typeof currentLeafId!="undefined"&&(currentLeafId=a),typeof currentParentId!=
"undefined"&&(!currentParentId||Number(currentParentId)===o)&&(currentParentId=a);const r=JSON.stringify(
i.math_steps_state||{});e.setAttribute("data-message-id",String(a)),e.setAttribute("data-math-steps-\
state",r),t&&(t.simplifySourceId=i.math_steps_state&&i.math_steps_state.simplify_source_id?Number(i.
math_steps_state.simplify_source_id):o>0?o:null);const c=e.closest?e.closest(".message-bubble"):null,
d=e.closest?e.closest(".message-group"):null;if(d){d.id=`msg-${a}`;let u=d.nextElementSibling;for(;u;){
const m=u;u=u.nextElementSibling,m.classList&&m.classList.contains("message-group")&&m.remove()}}if(c){
if(c.setAttribute("data-message-id",String(a)),c.setAttribute("data-math-steps-state",r),o>0){const u=String(
o),m=String(a);c.querySelectorAll("[onclick]").forEach(g=>{const b=g.getAttribute("onclick")||"";b.includes(
`'${u}'`)&&g.setAttribute("onclick",b.split(`'${u}'`).join(`'${m}'`))}),c.querySelectorAll(`[data-ms\
g-id="${u}"]`).forEach(g=>{g.setAttribute("data-msg-id",m)})}if(typeof allMessages!="undefined"&&Array.
isArray(allMessages)){const u=i.parent_id,m=allMessages.filter(y=>y&&(u?Number(y.parent_id)===Number(
u):!y.parent_id)).map(y=>y.id),g=m.indexOf(a);let b=c.querySelector('[data-version-switcher="1"]');if(m.
length>1&&g>=0){const y=m[g-1],v=m[g+1],k=`<button class="hover:text-white disabled:opacity-30" oncl\
ick="switchVersion(${y})" ${y?"":"disabled"}><i class="fas fa-chevron-left"></i></button><span>${g+1}\
 / ${m.length}</span><button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${v}\
)" ${v?"":"disabled"}><i class="fas fa-chevron-right"></i></button>`;if(!b){b=document.createElement(
"div"),b.className="flex items-center gap-2 text-[10px] text-gray-400 mt-1 select-none",b.setAttribute(
"data-version-switcher","1");const _=c.querySelector(".message-footer-meta");_?_.before(b):c.appendChild(
b)}b.innerHTML=k}}}}l(promoteMathStepsSimplifyBranch,"promoteMathStepsSimplifyBranch");async function restoreMathStepsSimplifyBranch(e,t){
if(!e||!t)return;const n=Number(e.getAttribute("data-message-id")||0);if(!Number.isFinite(n)||n<=0||
typeof allMessages!="undefined"&&Array.isArray(allMessages)&&allMessages.some(o=>o&&Number(o.parent_id)===
n)&&!confirm("\u3053\u306E\u3084\u3055\u3057\u3044\u8AAC\u660E\u306E\u30D6\u30E9\u30F3\u30C1\u3068\u305D\u306E\u7D9A\u304D\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u524A\u9664\u3057\u3066\u5143\u306E\u8AAC\u660E\u306B\u623B\u3057\u307E\u3059\u304B\uFF1F"))
return;const a=e.querySelector(".math-steps-restore");a&&(a.disabled=!0);try{const o=CHAT_CONFIG.urls.
deleteMessage.replace("0",String(n))+"?scope=branch",r=await apiFetch(o,{method:"DELETE"});if(!r||!r.
ok)throw new Error("\u5143\u306E\u8AAC\u660E\u306B\u623B\u305B\u307E\u305B\u3093\u3067\u3057\u305F");
const c=await r.json().catch(()=>({})),d=new Set(Array.isArray(c.deleted_ids)&&c.deleted_ids.length?
c.deleted_ids.map(u=>Number(u)):[n]);if(typeof allMessages!="undefined"&&Array.isArray(allMessages)){
let u=!0;for(;u;)u=!1,allMessages.forEach(k=>{k&&d.has(Number(k.parent_id))&&!d.has(Number(k.id))&&(d.
add(Number(k.id)),u=!0)});const m=allMessages.find(k=>k&&Number(k.id)===n),g=m?m.parent_id:null,b=allMessages.
filter(k=>k&&!d.has(Number(k.id)));allMessages.length=0,b.forEach(k=>allMessages.push(k));const y=Number(
t.simplifySourceId||0);let v=y>0&&b.some(k=>Number(k.id)===y)?y:null;if(!v){const k=b.filter(_=>g?Number(
_.parent_id)===Number(g):!_.parent_id);k.length?v=k[k.length-1].id:g&&b.some(_=>Number(_.id)===Number(
g))&&(v=g)}v&&typeof switchVersion=="function"?switchVersion(v):typeof renderThreadTree=="function"&&
(currentLeafId=b.length?b[b.length-1].id:null,renderThreadTree({animate:!1}))}else typeof loadMessages==
"function"&&typeof currentThreadId!="undefined"&&currentThreadId&&loadMessages(currentThreadId);showToast(
"\u5143\u306E\u8AAC\u660E\u306B\u623B\u3057\u307E\u3057\u305F","success",!1)}catch(o){showToast(o&&o.
message?o.message:"\u5143\u306E\u8AAC\u660E\u306B\u623B\u305B\u307E\u305B\u3093\u3067\u3057\u305F","\
error",!0),a&&(a.disabled=!1)}}l(restoreMathStepsSimplifyBranch,"restoreMathStepsSimplifyBranch"),window.
restoreMathStepsSimplifyBranch=restoreMathStepsSimplifyBranch;function requestMathStepsSimplify(e,t,n={}){
const i=getMathStepsRootState(e),a=mathStepsRootTargets(e);if(!i||!a)return;const o=n&&n.mode==="why"?
"why":"simplify",r=o==="why";if(!a.message_id){showToast(r?"\u56DE\u7B54\u304C\u4FDD\u5B58\u3055\u308C\u305F\u5F8C\u306B\u300C\u306A\u305C\u304B\u300D\u3092\u4F7F\u3048\u307E\u3059":
"\u56DE\u7B54\u304C\u4FDD\u5B58\u3055\u308C\u305F\u5F8C\u306B\u300C\u3082\u3063\u3068\u3084\u3055\u3057\u304F\u300D\u3092\u4F7F\u3048\u307E\u3059",
"info",!1);return}if(i.streaming){showToast("\u56DE\u7B54\u306E\u751F\u6210\u304C\u7D42\u308F\u3063\u3066\u304B\u3089\u4F7F\u3048\u307E\u3059",
"info",!1);return}if(e&&e.dataset&&e.dataset.simplifying)return;const c=!!(n&&n.allSteps),d=i.steps[i.
current];if(!c&&!d)return;const u=d?d.sourceIndex:0,m=d&&d.partIndex!==null&&d.partIndex!==void 0?d.
partIndex:null,g=c?{message_id:a.message_id,all_steps:!0,stream:!0,focus_step_index:u}:{message_id:a.
message_id,step_index:d.sourceIndex,stream:!0};r&&(g.mode="why"),!c&&d.partIndex!==null&&d.partIndex!==
void 0&&(g.part_index=d.partIndex);const b=r?'<i class="fas fa-circle-question" aria-hidden="true"><\
/i>\u306A\u305C\u304B':'<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>\u3082\u3063\u3068\u3084\u3055\u3057\u304F',
y=r?c?"\u5168\u30B9\u30C6\u30C3\u30D7\u306B\u7406\u7531\u3092\u8FFD\u52A0\u3057\u3066\u3044\u307E\u3059\u2026":
"\u7406\u7531\u3092\u8FFD\u52A0\u3057\u3066\u3044\u307E\u3059\u2026":c?"\u5168\u30B9\u30C6\u30C3\u30D7\u3092\u3084\u3055\u3057\u304F\u3057\u3066\u3044\u307E\u3059\u2026":
"\u3084\u3055\u3057\u304F\u3057\u3066\u3044\u307E\u3059\u2026",v=e?e.querySelector(r?".math-steps-si\
mplify":".math-steps-why"):null;t&&(t.dataset.busy="1",t.disabled=!0,t.innerHTML=`<i class="fas fa-c\
ircle-notch fa-spin" aria-hidden="true"></i>${y}`,n&&n.fromTap&&(t.classList.remove("math-steps-simp\
lify-pulse"),t.offsetWidth,t.classList.add("math-steps-simplify-pulse"))),v&&(v.disabled=!0,v.setAttribute(
"aria-disabled","true")),e&&(e.dataset.simplifying=c?"all":"single");const k=i.showAll?null:startMathStepsSimplifyReveal(
e,c,o);n&&n.fromTap&&playMathStepsSimplifyTapEffect(e,Object.assign({},n,{mode:o})),mathStepsStatus(
e,r?c?"\u5168\u30B9\u30C6\u30C3\u30D7\u306B\u3001\u306A\u305C\u305D\u3046\u3059\u308B\u304B\u306E\u7406\u7531\u3092\u8FFD\u52A0\u3057\u3066\u3044\u307E\u3059\u2026":
"\u3053\u306E\u30B9\u30C6\u30C3\u30D7\u306B\u3001\u306A\u305C\u305D\u3046\u3059\u308B\u304B\u306E\u7406\u7531\u3092\u8FFD\u52A0\u3057\u3066\u3044\u307E\u3059\u2026":
c?"\u5168\u30B9\u30C6\u30C3\u30D7\u3092\u3001\u3084\u3055\u3057\u3044\u8AAC\u660E\u306B\u5206\u3051\u3066\u3044\u307E\u3059\u2026":
"\u3053\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u3001\u3084\u3055\u3057\u3044\u8907\u6570\u306E\u30B9\u30C6\u30C3\u30D7\u306B\u5206\u3051\u3066\u3044\u307E\u3059\u2026");
const _=l(()=>{e&&delete e.dataset.simplifying,t&&(delete t.dataset.busy,t.classList.remove("math-st\
eps-simplify-pulse"),t.disabled=!1,t.setAttribute("aria-disabled","false"),t.innerHTML=b),v&&(v.disabled=
!!i.streaming,v.setAttribute("aria-disabled",i.streaming?"true":"false"))},"resetButtons"),C=l((L,F)=>{
if(c){const D=L?normalizeMathStepsMessageState(L.math_steps_state||{}):null,H=D&&D.expanded&&Object.
keys(D.expanded).length>0;if(!L||L.status!=="ok"||!H)throw new Error(mathStepsSimplifyErrorMessage(F,
L,o));i.simplified={},i.expanded=Object.assign({},D.expanded),i.steps=buildMathStepsDisplaySteps(i.originalSteps,
i.expanded);let R=-1;m!==null&&(R=i.steps.findIndex(X=>X.sourceIndex===u&&X.partIndex===m)),R<0&&(R=
i.steps.findIndex(X=>X.sourceIndex===u));const G=clampMathStepsIndex(R>=0?R:i.current,i.steps.length-
1),V=G!==i.current;i.current=G,i.maxReached=clampMathStepsIndex(Math.max(i.maxReached,i.current),i.steps.
length-1),i.showOriginal.clear(),L.already_expanded||promoteMathStepsSimplifyBranch(e,i,L),_(),mathStepsStatus(
e,r?`\u5168\u30B9\u30C6\u30C3\u30D7\u306B\u7406\u7531\u3092\u8FFD\u52A0\u3057\u307E\u3057\u305F\uFF08\u8A08${i.
steps.length}\u30B9\u30C6\u30C3\u30D7\uFF09`:L.already_expanded?`\u3059\u3067\u306B\u5168\u30B9\u30C6\u30C3\u30D7\u304C\u3084\u3055\u3057\u3044\u8AAC\u660E\u306B\u306A\u3063\u3066\u3044\u307E\u3059\uFF08\u8A08${i.
steps.length}\u30B9\u30C6\u30C3\u30D7\uFF09`:`\u5168\u30B9\u30C6\u30C3\u30D7\u3092\u3084\u3055\u3057\u3044\u8AAC\u660E\u306B\u5206\u3051\u307E\u3057\u305F\uFF08\u8A08${i.
steps.length}\u30B9\u30C6\u30C3\u30D7\uFF09`),V&&scheduleMathStepsProgress(e),typeof window.syncMathStepsChrome==
"function"&&window.syncMathStepsChrome(e);const W=mathStepsStepMarkdown(i,i.current);k&&!k.aborted&&
!i.showAll?finishMathStepsSimplifyReveal(e,k,W,()=>{i.renderedStep=i.current,i.renderedMarkdown=W,i.
renderedShowAll=!1,typeof window.syncMathStepsChrome=="function"&&window.syncMathStepsChrome(e),typeof window.
setActiveMathStepFromRoot=="function"&&window.setActiveMathStepFromRoot(e)}):paintMathStepsRoot(e,{direction:"\
fade"});return}let B=L&&Array.isArray(L.steps)?L.steps:[];if(!B.length&&L&&typeof L.text=="string"&&
L.text.trim()&&(B=[{title:d.title,body:L.text,mode:r?"why":""}]),!L||L.status!=="ok"||!B.length)throw new Error(
mathStepsSimplifyErrorMessage(F,L,o));const N=normalizeMathStepsExpanded({[String(d.sourceIndex)]:B})[String(
d.sourceIndex)];if(!N||!N.length)throw new Error(r?"\u7406\u7531\u3092\u8FFD\u52A0\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F":
"\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F");const P=normalizeMathStepsMessageState(
L.math_steps_state||{});i.simplified=Object.assign({},P.simplified),i.expanded=Object.assign({},i.expanded,
P.expanded,{[String(d.sourceIndex)]:N}),i.steps=buildMathStepsDisplaySteps(i.originalSteps,i.expanded),
i.current=clampMathStepsIndex(i.current,i.steps.length-1),i.showOriginal.delete(i.current),promoteMathStepsSimplifyBranch(
e,i,L),_();const I=N[m!==null?m:0]||N[0],T=clampMathStepsDepth(L&&L.depth||I&&I.depth,m!==null?2:1);
let A;if(r){const D=[];T>=2&&D.push(`Lv.${T}`),N.length>1&&D.push(`${N.length}\u30B9\u30C6\u30C3\u30D7`),
A=D.length?`\u7406\u7531\u3092\u8FFD\u52A0\u3057\u307E\u3057\u305F\uFF08${D.join("\u30FB")}\uFF09`:"\
\u7406\u7531\u3092\u8FFD\u52A0\u3057\u307E\u3057\u305F"}else A=m!==null?T>=3?`\u3055\u3089\u306B\u3084\u3055\u3057\u304F\u66F8\u304D\u76F4\u3057\u307E\u3057\u305F\uFF08Lv.${T}\
\u30FB${N.length}\u30B9\u30C6\u30C3\u30D7\uFF09\u3002\u6C17\u306B\u306A\u308B\u7B87\u6240\u3092\u9078\u3093\u3067\u300C\u308F\u304B\u3089\u306A\u3044\u300D\u3067\u3082\u805E\u3051\u307E\u3059`:
`\u3055\u3089\u306B\u3084\u3055\u3057\u304F\u66F8\u304D\u76F4\u3057\u307E\u3057\u305F\uFF08Lv.${T}\u30FB${N.
length}\u30B9\u30C6\u30C3\u30D7\uFF09`:`\u3084\u3055\u3057\u3044\u8AAC\u660E\u306B\u5206\u3051\u307E\u3057\u305F\uFF08${N.
length}\u30B9\u30C6\u30C3\u30D7\uFF09`;mathStepsStatus(e,A),typeof window.syncMathStepsChrome=="func\
tion"&&window.syncMathStepsChrome(e);const O=mathStepsStepMarkdown(i,i.current);k&&!k.aborted&&!i.showAll?
finishMathStepsSimplifyReveal(e,k,O,()=>{i.renderedStep=i.current,i.renderedMarkdown=O,i.renderedShowAll=
!1,typeof window.syncMathStepsChrome=="function"&&window.syncMathStepsChrome(e),typeof window.setActiveMathStepFromRoot==
"function"&&window.setActiveMathStepFromRoot(e)}):paintMathStepsRoot(e,{direction:"fade"})},"applyFi\
nalPayload");apiFetch(MATH_STEPS_SIMPLIFY_ROUTE,{method:"POST",headers:{"Content-Type":"application/\
json",Accept:"application/x-ndjson, application/json"},body:JSON.stringify(g)}).then(async L=>{const F=String(
L&&L.headers&&L.headers.get&&L.headers.get("content-type")||"").toLowerCase();if(!L.ok){const N=await L.
json().catch(()=>({}));throw new Error(mathStepsSimplifyErrorMessage(L.status,N,o))}if(F.includes("a\
pplication/x-ndjson")&&L.body&&typeof L.body.getReader=="function"){const N=L.body.getReader(),P=new TextDecoder;
let I="",T="",A=u,O=null,D=0;const H=l(R=>{const G=String(R||"").trim();if(!G)return;let V=null;try{
V=JSON.parse(G)}catch{return}if(!(!V||typeof V!="object")){if(V.type==="start"&&c&&V.focus_step_index!==
void 0&&V.focus_step_index!==null)A=Number(V.focus_step_index);else if(V.type==="delta"&&typeof V.content==
"string"){if(!c||A===u&&(V.step_index===void 0||Number(V.step_index)===u)){T+=V.content;const W=Date.
now();k&&W-D>=65&&(D=W,updateMathStepsSimplifyReveal(e,k,T))}}else if(V.type==="step_done"&&c){const W=Number(
V.completed)||0,X=Number(V.total)||0,ae=r?"\u5168\u30B9\u30C6\u30C3\u30D7\u306B\u7406\u7531\u3092\u8FFD\u52A0\u3057\u3066\u3044\u307E\u3059\u2026":
"\u5168\u30B9\u30C6\u30C3\u30D7\u3092\u3084\u3055\u3057\u304F\u3057\u3066\u3044\u307E\u3059\u2026",Q=X>
0?`${ae} (${W}/${X})`:ae;k&&(k.pillText&&(k.pillText.textContent=Q),T&&updateMathStepsSimplifyReveal(
e,k,T,{pillLabel:Q}))}else if(V.type==="done")O=V;else if(V.type==="error")throw new Error(mathStepsSimplifyErrorMessage(
Number(V.status)||502,V,o))}},"processLine");for(;;){const{done:R,value:G}=await N.read();if(R)break;
I+=P.decode(G,{stream:!0});const V=I.split(`
`);I=V.pop()||"";for(const W of V)H(W)}if(I+=P.decode(),I.trim()&&H(I),k&&T&&updateMathStepsSimplifyReveal(
e,k,T),!O)throw new Error(r?"\u7406\u7531\u3092\u8FFD\u52A0\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F":
"\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F");C(O,200);
return}const B=await L.json().catch(()=>({}));C(B,L.status)}).catch(L=>{k&&(k.aborted=!0),cancelMathStepsSimplifyReveal(
e),mathStepsStatus(e,""),showToast(L&&L.message?L.message:r?"\u7406\u7531\u3092\u8FFD\u52A0\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F":
"\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F","error",
!0),_()})}l(requestMathStepsSimplify,"requestMathStepsSimplify");function playMathStepsSimplifyTapEffect(e,t={}){
try{if(!e)return;const n=e.querySelector(".math-steps-body");if(!n)return;const i=n.getBoundingClientRect(),
a=!!(t&&t.allSteps),o=!!(t&&t.mode==="why"),r=Math.max(120,i.width||0),c=Math.max(80,i.height||0),d=typeof t.
clientX=="number"&&i.width>0?Math.max(12,Math.min(i.width-12,t.clientX-i.left)):r*.5,u=typeof t.clientY==
"number"&&i.height>0?Math.max(12,Math.min(i.height-12,t.clientY-i.top)):Math.min(72,c*.38),m=Math.hypot(
Math.max(d,r-d),Math.max(u,c-u)),g=Math.ceil(m*2.25);n.querySelectorAll(".math-steps-tap-fx").forEach(
A=>{try{A.remove()}catch{}});const y=document.createElement("div");y.className="math-steps-tap-fx"+(a?
" is-all":"")+(o?" is-why":""),y.setAttribute("aria-hidden","true"),y.style.setProperty("--tap-x",`${d}\
px`),y.style.setProperty("--tap-y",`${u}px`),y.style.setProperty("--tap-size",`${g}px`);const v=document.
createElement("span");v.className="math-steps-tap-flood",y.appendChild(v);const k=document.createElement(
"span");k.className="math-steps-tap-bloom",y.appendChild(k);const _=a?3:2;for(let A=0;A<_;A+=1){const O=document.
createElement("span");O.className=`math-steps-tap-wave is-wave-${A+1}`,y.appendChild(O)}const C=a?12:
8,L=a?-.35:.15;for(let A=0;A<C;A+=1){const O=document.createElement("span");O.className="math-steps-\
tap-spark"+(A%3===0?" is-lg":"");const D=L+Math.PI*2*A/C+Math.sin(A*2.1)*.22,R=(a?Math.min(m*.56,155):
Math.min(m*.44,118))*(.58+.42*Math.abs(Math.cos(A*1.7+.4))),G=Math.cos(D)*R,V=Math.sin(D)*R-(a?8:4);
O.style.setProperty("--sx",`${G.toFixed(1)}px`),O.style.setProperty("--sy",`${V.toFixed(1)}px`),O.style.
setProperty("--sdelay",`${A%4*32}ms`),y.appendChild(O)}n.appendChild(y),n.classList.remove("is-tap-b\
urst","is-all-burst"),n.offsetWidth,n.classList.add("is-tap-burst"),a&&n.classList.add("is-all-burst");
const F=Math.max(76,Math.min(r-76,d)),B=Math.max(38,u-14),N=document.createElement("span");N.className=
"math-steps-tap-badge"+(a?" is-all":"")+(o?" is-why":""),N.style.left=`${F}px`,N.style.top=`${B}px`;
const P=o?"fa-circle-question":"fa-wand-magic-sparkles",I=o?a?"\u5168\u30B9\u30C6\u30C3\u30D7\u306B\u7406\u7531\u3092\u8FFD\u52A0\u2026":
"\u306A\u305C\u304B\u2026":a?"\u5168\u30B9\u30C6\u30C3\u30D7\u3092\u3084\u3055\u3057\u304F\u2026":"\u3082\
\u3063\u3068\u3084\u3055\u3057\u304F\u2026";N.innerHTML=`<i class="fas ${P}" aria-hidden="true"></i>${I}`,
n.appendChild(N),setTimeout(()=>{try{y.remove()}catch{}},a?1200:1e3),setTimeout(()=>{try{N.remove()}catch{}},
1180),setTimeout(()=>{try{n.classList.remove("is-tap-burst","is-all-burst")}catch{}},a?650:520)}catch{}}
l(playMathStepsSimplifyTapEffect,"playMathStepsSimplifyTapEffect");function emptyCacheSaving(){return{
low:0,high:0,without_cache_low:0,without_cache_high:0,active:!1,calls:0}}l(emptyCacheSaving,"emptyCa\
cheSaving");function addCacheSavingPart(e,t,n,i,a,o=!1){e&&(e.low+=Number(t)||0,e.high+=Number(n)||0,
e.without_cache_low+=Math.max(0,Number(i)||0),e.without_cache_high+=Math.max(0,Number(a)||0),o&&(e.active=
!0,e.calls=(e.calls||0)+1))}l(addCacheSavingPart,"addCacheSavingPart");function mergeCacheSaving(e,t){
!e||!t||(e.low+=Number(t.low)||0,e.high+=Number(t.high)||0,e.without_cache_low+=Math.max(0,Number(t.
without_cache_low)||0),e.without_cache_high+=Math.max(0,Number(t.without_cache_high)||0),t.active&&(e.
active=!0,e.calls=(e.calls||0)+(t.calls||1)))}l(mergeCacheSaving,"mergeCacheSaving");function diffCacheSaving(e,t){
const n=Math.max(0,((e==null?void 0:e.calls)||0)-((t==null?void 0:t.calls)||0));return{low:((e==null?
void 0:e.low)||0)-((t==null?void 0:t.low)||0),high:((e==null?void 0:e.high)||0)-((t==null?void 0:t.high)||
0),without_cache_low:Math.max(0,((e==null?void 0:e.without_cache_low)||0)-((t==null?void 0:t.without_cache_low)||
0)),without_cache_high:Math.max(0,((e==null?void 0:e.without_cache_high)||0)-((t==null?void 0:t.without_cache_high)||
0)),active:n>0,calls:n}}l(diffCacheSaving,"diffCacheSaving");function costCacheSavingBadge(e){const t=e==
null?void 0:e.cache_saving;if(!e||!e.priced||!(t!=null&&t.active))return"";const n=1e-12,i=Number(t.
low)||0,a=Number(t.high)||0,o=Number(t.without_cache_low)||0,r=Number(t.without_cache_high)||0;if(Math.
abs(i)<=n&&Math.abs(a)<=n)return"";if(i>n){const c=o>n?Math.round(i/o*100):0,d=r>n?Math.round(a/r*100):
0,u=Math.min(c,d),m=Math.max(c,d);return m>0?u!==m?`\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5 -${u}\u301C${m}\
%\uFF09`:`\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5 -${u}%\uFF09`:`\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5 -${costMoneyText(
i)}\uFF09`}if(a<-n){const c=-a,d=-i,u=r>n?Math.round(c/r*100):0,m=o>n?Math.round(d/o*100):0,g=Math.min(
u,m),b=Math.max(u,m);return b>0?g!==b?`\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5 +${g}\u301C${b}%\uFF09`:
`\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5 +${g}%\uFF09`:`\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5 +${costMoneyText(
c)}\uFF09`}return"\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5\u5DEE\u984D\u3042\u308A\uFF09"}l(costCacheSavingBadge,
"costCacheSavingBadge");function costCacheSavingLabel(e,t=null){const n=e==null?void 0:e.cache_saving;
if(!e||!e.priced||!(n!=null&&n.active))return"";const i=1e-12,a=Number(n.low)||0,o=Number(n.high)||0,
r=Number(n.without_cache_low)||0,c=Number(n.without_cache_high)||0,d=c-r>i?`${costMoneyText(r)}\u301C${costMoneyText(
c)}`:costMoneyText(r);if(Math.abs(a)<=i&&Math.abs(o)<=i)return"\u30AD\u30E3\u30C3\u30B7\u30E5\u52B9\u679C: \u5DEE\u984D\u306A\u3057\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5\u306A\u3057\u4E88\u60F3\u3068\u540C\u984D\uFF09";
if(a>i){const u=o-a>i?`${costMoneyText(a)}\u301C${costMoneyText(o)}`:costMoneyText(a),m=t?o-a>i?`\u7D04${jpyMoneyText(
a*t.rate)}\u301C${jpyMoneyText(o*t.rate)}`:`\u7D04${jpyMoneyText(a*t.rate)}`:"",g=r>i?a/r*100:null,b=c>
i?o/c*100:null;let y="";g!==null&&b!==null&&Math.abs(g-b)>=.1?y=`${Math.min(g,b).toFixed(1)}\u301C${Math.
max(g,b).toFixed(1)}%\u5B89`:(g!==null||b!==null)&&(y=`${(g!=null?g:b).toFixed(1)}%\u5B89`);const v=[
m,y,`\u30AD\u30E3\u30C3\u30B7\u30E5\u306A\u3057\u4E88\u60F3 ${d}`].filter(Boolean).join("\u30FB");return`\
\u30AD\u30E3\u30C3\u30B7\u30E5\u52B9\u679C: ${u} \u7BC0\u7D04\uFF08${v}\uFF09`}if(o<-i){const u=-o,m=-a,
g=m-u>i?`+${costMoneyText(u)}\u301C+${costMoneyText(m)}`:`+${costMoneyText(u)}`,b=t?m-u>i?`\u7D04${jpyMoneyText(
u*t.rate)}\u301C${jpyMoneyText(m*t.rate)}\u5897`:`\u7D04${jpyMoneyText(u*t.rate)}\u5897`:"",y=c>i?u/
c*100:null,v=r>i?m/r*100:null;let k="";y!==null&&v!==null&&Math.abs(y-v)>=.1?k=`+${Math.min(y,v).toFixed(
1)}\u301C${Math.max(y,v).toFixed(1)}%`:(y!==null||v!==null)&&(k=`+${(y!=null?y:v).toFixed(1)}%`);const _=[
b,k,"\u66F8\u8FBC/\u4FDD\u5B58\u30B3\u30B9\u30C8",`\u30AD\u30E3\u30C3\u30B7\u30E5\u306A\u3057\u4E88\u60F3 ${d}`].
filter(Boolean).join("\u30FB");return`\u30AD\u30E3\u30C3\u30B7\u30E5\u52B9\u679C: ${g} \u5897\u52A0\uFF08${_}\
\uFF09`}return`\u30AD\u30E3\u30C3\u30B7\u30E5\u52B9\u679C: +${costMoneyText(-a)}\u5897\u301C${costMoneyText(
o)}\u7BC0\u7D04\uFF08\u30AD\u30E3\u30C3\u30B7\u30E5\u306A\u3057\u4E88\u60F3 ${d}\uFF09`}l(costCacheSavingLabel,
"costCacheSavingLabel");function costCacheSavingToneClass(e){const t=e==null?void 0:e.cache_saving;return t!=
null&&t.active?t.low>1e-12?"text-emerald-300":t.high<-1e-12?"text-amber-300":"text-gray-300":"text-g\
ray-400"}l(costCacheSavingToneClass,"costCacheSavingToneClass");function fillCostCacheSaving(e,t){if(!e)
return;const n=t==null?void 0:t.cache_saving;if(!t||!t.priced||!(n!=null&&n.active)){e.textContent="",
e.classList.add("hidden");return}e.classList.remove("hidden","text-emerald-300","text-amber-300","te\
xt-gray-300","text-gray-400"),e.classList.add(costCacheSavingToneClass(t)),e.textContent=costCacheSavingLabel(
t,costJpyRate),costJpyRate||loadJpyRate().then(i=>{i&&e.isConnected&&(e.textContent=costCacheSavingLabel(
t,i))})}l(fillCostCacheSaving,"fillCostCacheSaving");function costItemCacheSavingText(e){const t=e==
null?void 0:e.cache_saving;if(!e||!e.priced||!(t!=null&&t.active))return"";const n=1e-12,i=Number(t.
low)||0,a=Number(t.high)||0,o=Number(t.without_cache_low)||0,r=Number(t.without_cache_high)||0;if(Math.
abs(i)<=n&&Math.abs(a)<=n)return"\u30AD\u30E3\u30C3\u30B7\u30E5\u5DEE\u984D\u306A\u3057";if(i>n){const c=a-
i>n?`${costMoneyText(i)}\u301C${costMoneyText(a)}`:costMoneyText(i),d=o>n?i/o*100:null,u=r>n?a/r*100:
null,m=d!==null&&u!==null&&Math.abs(d-u)>=.1?`\uFF08${Math.min(d,u).toFixed(1)}\u301C${Math.max(d,u).
toFixed(1)}%\u5B89\uFF09`:d!==null||u!==null?`\uFF08${(d!=null?d:u).toFixed(1)}%\u5B89\uFF09`:"";return`\
\u30AD\u30E3\u30C3\u30B7\u30E5\u7BC0\u7D04 ${c}${m}`}if(a<-n){const c=-a,d=-i;return`\u30AD\u30E3\u30C3\u30B7\u30E5\u5897 ${d-
c>n?`+${costMoneyText(c)}\u301C+${costMoneyText(d)}`:`+${costMoneyText(c)}`}`}return`\u30AD\u30E3\u30C3\u30B7\u30E5\u5DEE\u984D +${costMoneyText(
-i)}\u301C-${costMoneyText(a)}`}l(costItemCacheSavingText,"costItemCacheSavingText");
