const {chromium}=require("playwright"),assert=require('node:assert'),path=require('node:path'),url=require('node:url');
(async()=>{
const b=await chromium.launch({executablePath:process.env.CHROME_PATH||undefined,headless:true});
try{
const p=await b.newPage({viewport:{width:1360,height:951},offline:true});
const err=[];p.on('pageerror',e=>err.push(e.message));
await p.goto(url.pathToFileURL(path.resolve(__dirname,"reports/details.html")).href);
const ok=async()=>{assert.deepEqual(err,[]);assert(!/NaN|Infinity|undefined/.test(await p.locator('main').innerHTML()))};
const n=await p.locator('#case option').count();await ok();assert(n>0);
const rows=id=>p.locator('#'+id+' tbody tr').count();
assert.equal(await rows('compare'),5);
if(n===60){
 assert.equal(await rows('mac'),10);assert.equal(await rows('stat'),2);assert.equal(await rows('speed'),3);assert.equal(await rows('inference'),8);
 assert.equal(await rows('ops'),4);assert.equal(await rows('batches'),4);assert.equal(await rows('attrib'),4);
}
for(let s of ['v5','v6','v5c']){
 await p.click('#'+s);for(let k of ['gap','seen','old','new','ba_gain','end']){
 await p.selectOption('#metric',k);await p.selectOption('#estimand',k);await ok();
 }}
for(const u of ['seen','gap']){await p.selectOption('#legacyMetric',u);await p.selectOption('#legacyArm','ema');await ok()}
for(let k of ['unique','periodic','random','ema']){await p.selectOption('#scope',k);await ok()}
for(let j=0;j<n;j++){
 await p.selectOption('#case',String(j));await p.selectOption('#stage',String(2+j%2));
 await p.selectOption('#clockmetric',['R','g','shock'][j%3]);assert(await p.locator('#actplot polyline').count()===1);await p.selectOption('#arm',['ema','periodic','random'][j%3]);
 await p.selectOption('#task',['latest','old','all'][j%3]);assert(await p.locator('#plot circle').count()>=11);
 await p.locator('#plot svg').press('ArrowLeft');await ok();
}
for(let i=0;i<5;++i)await p.uncheck('#toggle'+i);
await p.check('#toggle1');await ok();
const [file]=await Promise.all([p.waitForEvent('download'),p.click('button[data-save="events"]')]);
assert.equal(file.suggestedFilename(),'SOMA_events.csv');await file.delete();
await p.setViewportSize({width:390,height:840});await p.waitForTimeout(380);
assert(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
await ok();
console.log('PASS offline desktop & mobile, V5/V6/V5-C, comparison and guard tables, six metrics, CSV, charts and instrumented cases',n);
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
