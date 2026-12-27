// Exercise the local page's data binding without opening a browser or accessing any network.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const html=fs.readFileSync('index.html','utf8');
const data=html.split('type="application/json">')[1].split('</script>')[0];
const src=html.split('<script>')[1].split('</script>')[0];
const dom={};
function element(id){if(dom[id])return dom[id];let h='';
 return dom[id]={value:'',textContent:id==='data'?data:'',get innerHTML(){return h},set innerHTML(v){h=v;this.value=h.match(/<option value="([^"]*)"/)?.[1]??''; if(id==='legend')for(let i=0;i<6;i++)element('line'+i).checked=i<4}}}
const cx={document:{getElementById:element,querySelectorAll:()=>[]},location:{hash:''},URLSearchParams,history:{replaceState(){}},setInterval(){},console,assert};
vm.runInNewContext(src+`
for(const d of Object.keys(data.dataset)){
 choose(d);
 if(!rows.length)assert($('interactive').hidden);
 for(const e of rows){
  for(const g of ['C','Cplus']){
   $('gate').value=g;choose(d,e.file);assert(cur.file===e.file);assert($('table').innerHTML.includes(pct(cur.policies[g+'_ema'].primary)));
   assert($('calls').innerHTML.length>8);
   for(const t of ['mean',...Object.keys(cur.policies.plain.curve.at(-1)).filter(x=>!['t','mean'].includes(x))]){
    $('task').value=t;draw();const h=$('graphs').innerHTML;
    assert(!/NaN|undefined|Infinity/.test(h));
    if(t==='mean')assert.equal((h.match(/<circle/g)||[]).length,88)
   }
  }
 }
}
console.log('data binding OK',data.records.length);
`,cx);
