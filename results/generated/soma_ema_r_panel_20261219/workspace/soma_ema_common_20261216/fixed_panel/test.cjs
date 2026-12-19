// Offline smoke test of all 90 interactive states against the embedded audit data.
const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert');
const html=fs.readFileSync(path.join(__dirname,'../reports/fixed_penalty.html'),'utf8');
const matches=Array.from(html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g),m=>m[1]);
const values=JSON.parse(matches[0]), elements={};
function newNode(props={}){
 return Object.assign({innerHTML:'',textContent:'',hidden:false,value:'',dataset:{},clientWidth:931,addEventListener(n,fn){this[n]=fn},setAttribute(k,v){this[k]=v},click(){},remove(){}},props);
}
for(const m of html.matchAll(/<[^>]*\sid="([^"]+)"[^>]*>/g)){
 assert(!elements[m[1]],m[1]);elements[m[1]]=newNode({id:m[1],hidden:m[0].includes('hidden')});
}
const buttons=Array.from(html.matchAll(/<button[^>]*data-tab="([^"]+)"/g),m=>newNode({dataset:{tab:m[1]}}));
const tabs=buttons.map(v=>elements[v.dataset.tab]);
const byId=id=>elements[id];
Object.assign(byId('raw'),{textContent:matches[0]});
Object.entries({source:'product_fourier',seed:'9001',arm:'ema_R',which:'1'}).forEach(([k,v])=>byId(k).value=v);
const blobs=[];
const context={document:{getElementById:byId,querySelectorAll:t=>t==='.tab'?tabs:buttons,createElement:()=>newNode(),body:{appendChild(){}}},window:newNode(),URL:{createObjectURL(b){blobs.push(b);return 'blob'},revokeObjectURL(){}},Blob,setTimeout:()=>0};
vm.runInNewContext(matches[1],context);
assert.strictEqual(tabs.length,4);
for(const b of buttons){b.click();assert(!byId(b.dataset.tab).hidden);assert.equal(tabs.filter(t=>!t.hidden).length,1)}
buttons[0].click();
let n=0;
for(const r of values.cases)for(const e of r.events){
 for (const [name,v]of Object.entries({source:r.family,seed:r.seed,arm:r.arm,which:e.index}))byId(name).value=String(v);
 byId('time').clientWidth=n%2?264:1040;
 byId('arm').change();
 for(const id of ['decision','gain','unit','verdict','time','signal','tasks','times','train','overview','replica','seedrows','gainTable','unitTable']){
   const str=byId(id).innerHTML;
   assert(str&& !/NaN|undefined|null|Infinity|\[object Object\]/.test(str),[id,str.slice(0,160)]);
 }
 assert(byId('decision').innerHTML.includes(String(e.when)));
 assert(byId('unit').innerHTML.includes(e.raw_cost.toFixed(8)));
 assert(byId('gain').innerHTML.includes(e.gain.toFixed(9)));
 assert(byId('train').innerHTML.includes(e.train_loss.toFixed(7)));
 assert(byId('times').innerHTML.includes(r.BA.toFixed(3)+'%'));
 if(e.alarm)assert(byId('signal').innerHTML.includes(e.alarm_score.toFixed(4)));
 if(e.reason==='deadline')assert(byId('signal').innerHTML.includes('兜底'));
 n++;
}
console.log('Cases',n,'tables',Object.keys(elements).length,'first sample',byId('overview').innerHTML.slice(0,360));
byId('export').click();byId('exportBA').click();
Promise.all(blobs.map(b=>b.text())).then(s=>{
 assert(s.length===2);assert(s[0].split('\n').length===91&&s[1].split('\n').length===46);console.log('CSV exports OK');
})
