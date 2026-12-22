const {chromium}=require("playwright"), assert=require("node:assert/strict"), url=require("node:url"), path=require("node:path"), fs=require("node:fs");
(async()=>{
 const file=path.join(__dirname,"reports","index.html");
 const d=JSON.parse(fs.readFileSync(path.join(__dirname,"reports","comparison.json"),'utf8'));
 const b=await chromium.launch({executablePath:process.env.CHROME_PATH||undefined,headless:true});
 try {
  const p=await b.newPage({viewport:{width:1280,height:864},offline:true});
  const errors=[];p.on("pageerror",e=>errors.push(e.message));
  await p.goto(url.pathToFileURL(file).href);
  const cnt=id=>p.locator('#'+id+' tbody tr').count();
  const ok=async()=>{assert.equal(errors.length,0,errors.join('\n')); assert(!/NaN|undefined|Infinity/.test(await p.locator('main').innerText()))};
  await ok();
  for(const stage of ["added","before","pooled"]){
   await p.click('#batch [data-id='+stage+']');
   for(const control of ['periodic','random']){
    await p.click('#against [data-id='+control+']');
    assert.equal(await cnt('table'),5);assert.equal(await cnt('compare'),5);
    assert.equal(await p.locator('#forest .point').count(),5);
    const z=d.tests.find(x=>x.batch===stage&&x.dataset==='macro'&&x.control===control);
    if(stage==='added')assert((await p.locator('#compare').innerText()).includes(z.holm.toFixed(5)));
    await ok();
   }
   for(const ds of ['macro','controlled','cifar','dsprites','shapes3d']){
    await p.selectOption("#domain",ds);
    assert.equal(await cnt('pairs'),stage==='pooled'?24:12);
    const head=d.paired.find(q=>q.dataset===ds&&q.batch===stage);
    const first=await p.locator('#pairs tbody tr').first().innerText();
    for(const k of ['ema','periodic','random'])assert(first.includes(head[k].toFixed(4)+'%'));
    assert.equal(await cnt('budget'),3);assert.equal(await cnt('more'),3);await ok();
   }
  }
  for(const width of [740,390,320]){
   await p.setViewportSize({width,height:840});
   assert(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  }
  for(const link of await p.locator("a[href]").evaluateAll(x=>x.map(u=>u.getAttribute("href")))){
   if(!link.startsWith('#'))assert(fs.existsSync(path.resolve(path.dirname(file),link.split('#')[0])),link)
  }
  console.log("PASS offline 3 cohorts, 2 controls, 5 scopes, paired scores, p-values, mobile layout and report links");
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
