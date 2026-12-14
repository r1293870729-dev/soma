/* Execute real viewer and real data with an in-memory DOM contract adapter. */
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const ROOT=path.resolve(__dirname,'..'),REPORT=path.join(ROOT,'reports');let sandbox,nodes={},checks=0,lastBlob;
class Element{
 constructor(tag){this.tagName=tag;this.children=[];this.attrs={};this.listeners={};this._value='';this._text='';this.style={};this.hidden=false;this.checked=false;this.classList={add:()=>{}};}
 set id(v){this._id=v;nodes[v]=this;}get id(){return this._id;}
 setAttribute(k,v){this.attrs[k]=String(v);}getAttribute(k){return this.attrs[k];}
 append(...ns){for(let n of ns){this.children.push(n);if(this.tagName==='select'&&!this._value&&n.tagName==='option')this._value=n.value;if(n.tagName==='script'&&n.src)vm.runInContext(fs.readFileSync(path.resolve(REPORT,n.src),'utf8'),sandbox,{filename:n.src});}}
 replaceChildren(...ns){this.children=[];this._text='';if(this.tagName==='select')this._value='';this.append(...ns);}
 get options(){return this.children.filter(n=>n.tagName==='option');}get value(){return this._value;}set value(v){this._value=String(v);}
 get textContent(){return this._text+this.children.map(n=>n.textContent).join('');}set textContent(v){this._text=String(v);this.children=[];}
 set innerHTML(v){this._html=v;this.children=[];}get innerHTML(){return this._html||'';}
 addEventListener(k,f){(this.listeners[k]||=[]).push(f);}dispatch(k,e={}){for(let f of this.listeners[k]||[])f({key:'',preventDefault(){},...e});}click(){this.dispatch('click');}
 getBoundingClientRect(){let a=(this.attrs.viewBox||'0 0 1000 400').split(' ').map(Number);return {left:0,top:0,width:a[2],height:a[3]};}get offsetHeight(){return 120;}
}
const descendants=n=>n.children.flatMap(c=>[c,...descendants(c)]);
function serialize(n){let esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');if(n.tagName==='#text')return esc(n._text);let a={...n.attrs};if(n.tagName==='svg')a.xmlns='http://www.w3.org/2000/svg';return '<'+n.tagName+Object.entries(a).map(([k,v])=>' '+k+'="'+esc(v)+'"').join('')+'>'+esc(n._text)+n.children.map(serialize).join('')+'</'+n.tagName+'>';}
async function main(){
 const page=fs.readFileSync(path.join(REPORT,'index.html'),'utf8');
 for(let m of page.matchAll(/<([a-z]+)[^>]*\bid="([^"]+)"[^>]*>/g)){let n=new Element(m[1]);n.id=m[2];let v=/\bvalue="([^"]*)"/.exec(m[0]);if(v)n.value=v[1];}
 for(let m of page.matchAll(/<select\b[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)){let chosen;for(let o of m[2].matchAll(/<option\b([^>]*)>(.*?)<\/option>/g)){let n=new Element('option');n.value=/value="([^"]*)"/.exec(o[1])?.[1]??o[2];n.textContent=o[2];nodes[m[1]].append(n);if(/\bselected\b/.test(o[1]))chosen=n.value;}if(chosen)nodes[m[1]].value=chosen;}
 const document={body:new Element('body'),getElementById:id=>{assert(nodes[id],'Missing control '+id);return nodes[id];},createElement:tag=>new Element(tag),createElementNS:(ns,tag)=>new Element(tag),createTextNode:text=>{let n=new Element('#text');n.textContent=text;return n;},querySelectorAll:q=>{let m=/^#(\w+) input$/.exec(q);assert(m,q);return descendants(nodes[m[1]]).filter(n=>n.tagName==='input');}};
 const window={innerWidth:1500,innerHeight:1000,addEventListener:()=>{}};window.parent=window;
 sandbox=vm.createContext({window,document,console,localStorage:{setItem(){}},URLSearchParams,ResizeObserver:class{observe(){}},Blob,URL:{createObjectURL:b=>{lastBlob=b;return 'blob:unit';},revokeObjectURL(){}},Image:class{},XMLSerializer:class{serializeToString(n){return serialize(n);}},setTimeout(){}});
 for(let name of ['../data/manifest.js','summary.js','../data/replay45_manifest.js','replay45_summary.js','chart.js','viewer.js'])vm.runInContext(fs.readFileSync(path.resolve(REPORT,name),'utf8'),sandbox,{filename:name});

 const svg=id=>nodes[id].children.find(n=>n.tagName==='svg'),check=(ok,msg)=>{assert(ok,msg);checks++;},set=(id,v)=>{nodes[id].value=v;nodes[id].dispatch('change');},inputs=id=>descendants(nodes[id]).filter(n=>n.tagName==='input');
 set('cohort','historical60');
 check(nodes.unit.options.length===60,'60 original single-seed parents');
 check(nodes.unit.value==='dsprites_z4_seed10','Default kept from historical viewer');
 check(nodes.aggregateTable.innerHTML.includes('113/120'),'Actual Xi D1 result');
 check(svg('score_xi').textContent.includes('rise_d1'),'Real derivative plot');
 let xiSvg=svg('score_xi');check(descendants(xiSvg).filter(n=>n.tagName==='circle').length===122,'61 derivative points and61 threshold points');
 check(descendants(xiSvg).filter(n=>n.tagName==='text'&&/^\d{4}$/.test(n._text)).length>=61,'Single-step window tick labels');
 check(+xiSvg.getAttribute('width')>1100,'Single-step window scroll width');
 const load=unit=>set('unit',unit);
 const getData=()=>JSON.parse(fs.readFileSync(path.join(ROOT,'data',nodes.cohort.value==='replay45'?'replay45':'',nodes.unit.value+'.json'),'utf8'));
 const derivative=(a,k,abs=false)=>a.map((v,i)=>i<k||a.slice(i-k,i+1).some(x=>typeof x!=='number'||!Number.isFinite(x))?null:(abs?Math.abs(v-a[i-k]):v-a[i-k])/k);
 // Execute actual JS transforms, compare all points against independent Node implementation.
 for(const unit of ['dsprites_z4_seed10','controlled_z2_seed0','cifar_z64_seed12']){
  load(unit);let b=getData();
  for(const mid of Object.keys(b.raw))for(const kind of ['rise_d1','abs_d1','rise_d5','abs_d5','rise_d10','abs_d10']){
   let k=+kind.split('d').pop(),ref=derivative(b.raw[mid],k,kind.startsWith('abs_'));
   sandbox.testArray=b.raw[mid];sandbox.testKind=kind;
   let got=vm.runInContext('transform(testArray,testKind,0)',sandbox);check(JSON.stringify(got)===JSON.stringify(ref),'JS independent derivative '+unit+' '+mid+' '+kind);
  }
 }
 load('controlled_z4_seed0');set('normalization','z');check(nodes.status.textContent.includes('标准差为0'),'Zero variance z-score explicitly undefined');
 check(!descendants(svg('score_xi')).some(n=>n.tagName==='circle'),'No fake zero-variance zscore');
 set('branch','stable');check(nodes.branch.value==='changing'&&nodes.status.textContent.includes('没有配对稳定流'),'No fabricated controlled stable branch');
 set('scope','controlled');check(!nodes.pairTable.innerHTML.includes('31'),'Pairwise subset follows scope');
 load('dsprites_z4_seed10');set('scope','dsprites');check(nodes.aggregateTable.innerHTML.includes('27/30'),'Dataset scope changes actual results');
 check(nodes.pairTable.innerHTML.includes('15'),'Dataset common-calibration subset');
 set('normalization','raw');set('transform','rise_d1');set('cut',2000);set('budget',10);set('horizon',30);
 let oldPaths=descendants(svg('score_xi')).filter(n=>n.tagName==='path').map(n=>n.attrs.d);set('horizon',100);
 check(JSON.stringify(oldPaths)===JSON.stringify(descendants(svg('score_xi')).filter(n=>n.tagName==='path').map(n=>n.attrs.d)),'Horizon changes scoring only, no threshold or path refitting');
 set('horizon',30);
 let buttons=descendants(nodes.score_xi).filter(n=>n.tagName==='button');buttons.find(n=>n.textContent==='导出本窗口CSV').click();let csv=await lastBlob.text(),b=getData();
 check(csv.split('\n').length===123,'CSV includes61score and61threshold rows plus header');
 check(csv.includes(String(b.raw.xi[2000]-b.raw.xi[1999])),'CSV preserves exact primary backward difference');
 check(csv.includes('报警标记'),'CSV includes explicit actual alarm flag');
 check(csv.includes('"历史 Ξ · rise_d1","2001","2000","1"'),'CSV actual first switch flag and pre-update clock');
 check(csv.includes('归档60条件导数开发分析')&&!csv.includes('当前45条件'),'Correct source label in threshold andscore exports');
 set('branch','stable');check(nodes.status.textContent.includes('没有输入切换'),'Stable branch semantics');
 check(!svg('score_xi').textContent.includes('切换2001'),'No false switch marker on stable chart');
 let paths=descendants(svg('score_xi')).filter(n=>n.tagName==='path');check(paths.length===2,'Stable data and frozen calibration threshold plotted');
 set('transform','abs_d5');set('budget',20);set('cut','full');set('normalization','rank');check(svg('score_xi').getAttribute('width')==='1000','Fullrange width usable');
 for(let input of inputs('choices'))if(!input.disabled){input.checked=true;input.dispatch('change');}
 check(nodes.scoreCharts.children.length===9,'All9 available candidate metrics selectable');
 set('branch','changing');set('cut',1000);set('radius',30);set('normalization','raw');set('transform','rise_d1');set('budget',10);
 fs.writeFileSync(path.join(REPORT,'figures/interactive_derivative_actual.svg'),serialize(svg('score_xi')));
 set('cohort','replay45');check(nodes.unit.options.length===45,'45 latest exact replay parents separate from60');check(nodes.unit.value==='replay45__product_fourier_z4_seed201','New fixed default');check(nodes.aggregateTable.innerHTML.includes('73/90'),'Actual new single-stage D1 result');check(nodes.aggregateTable.innerHTML.includes('71/90'),'Same-parent stage-aware contrast result');check(nodes.aggregateTable.innerHTML.includes('78/90'),'Same-parent MSE result');check(inputs('choices').find(x=>x.value==='xi_stage').checked,'Stage-aware contrast selectable');
 load('replay45__product_fourier_z2_seed201');set('branch','stable');check(nodes.branch.value==='stable','Latest controlled has genuine stable branch');check(nodes.status.textContent.includes('没有输入切换'),'New stable semantics');set('scope','controlled');check(svg('frontier'),'Controlled stable FAR frontier available in latest cohort');
 set('branch','changing');set('scope','all');set('normalization','raw');set('transform','rise_d1');set('cut',1000);set('radius',30);set('budget',10);set('horizon',30);check(descendants(svg('score_xi')).filter(n=>n.tagName==='circle').length===91,'61 latest derivatives and30 monitoring-threshold points at first switch');
 check(nodes.probeNote.textContent.includes('固定S1')&&nodes.probeNote.textContent.includes('25步'),'New true fixed S1 probe metadata');let nb=getData();check(descendants(svg('probeChart')).filter(n=>n.tagName==='circle').length===Object.values(nb.probes).slice(0,1)[0].filter((v,i)=>v!==null&&i+1>=970&&i+1<=1030).length,'Only actual25-step probe measurements plotted');
 let newtools=descendants(nodes.score_xi).filter(n=>n.tagName==='button');newtools.find(n=>n.textContent==='导出本窗口CSV').click();let nCSV=await lastBlob.text();check(nCSV.includes('最新45条完整重放')&&!nCSV.includes('归档60条件导数开发分析'),'Latest exports identify correct cohort');
 let pathBefore=descendants(svg('score_xi')).filter(n=>n.tagName==='path').map(n=>n.attrs.d);set('horizon',100);check(JSON.stringify(pathBefore)===JSON.stringify(descendants(svg('score_xi')).filter(n=>n.tagName==='path').map(n=>n.attrs.d)),'New H never refits threshold');set('horizon',30);set('normalization','z');check(nodes.status.textContent.includes('标准差为0'),'New constant cal zscore not fabricated');set('normalization','raw');
 for(let input of inputs('choices'))if(!input.disabled){input.checked=true;input.dispatch('change');}check(nodes.scoreCharts.children.length===10,'All10 new scalar metrics selectable');
 set('cut','training');check(svg('score_xi').textContent.includes('3000'),'Full3000 view available');set('cohort','historical60');check(nodes.unit.options.length===60&&nodes.aggregateTable.innerHTML.includes('113/120'),'Original60 restored without pooled results');set('cohort','replay45');
 fs.writeFileSync(path.join(REPORT,'figures/interactive_single_stage_derivative.svg'),serialize(svg('score_xi')));
 const report={status:'PASS',control_checks:checks,real_viewer_code:true,real_data:true,DOM_adapter:true,browser_visual_acceptance:false,actual_perstep_points_verified:61,causal_js_derivatives_verified:true,zero_variance_not_imputed:true,stable_branch_semantics_verified:true,horizon_does_not_refit_threshold:true,raw_CSV_export_verified:true};
 fs.writeFileSync(path.join(REPORT,'control_check.json'),JSON.stringify(report,null,2)+'\n');console.log(report);
}
main().catch(e=>{console.error(e);process.exit(1);});
