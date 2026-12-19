"""Offline tests, in temporary copies of the generated HTML and isolated profiles."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,subprocess,re,json
root=Path(__file__).resolve().parent
highlight=(root/'index.html').read_text()
data=json.loads(re.search(r'id="payload">(.*?)</script>',highlight,re.S)[1])
assert data['audit']['csv']==(root/'EMA_R_protocols.csv').read_text(encoding='utf-8-sig')
assert data['csv']==(root/'EMA_R_highlights.csv').read_text(encoding='utf-8-sig')
with (root/'EMA_R_highlights.csv').open(encoding='utf-8-sig')as f:
 rows=list(csv.DictReader(f))
assert len(rows)==25 and len(data['dev'])==len(data['fixedDev'])==4
for r in rows:
 a,b,c=[float(r[x])for x in ['EMA-R','定时','随机']]
 x=min(b,c)-a if '缺口' in r['指标'] else a-max(b,c)
 assert x>0 and abs(x-float(r['有利差']))<1.e-8,r
for t in re.findall('href="([^"]+)"',highlight.split('<script')[0]):
 assert t.startswith('#') and ('id="'+t[1:]+'"') in highlight,t
assert not any(s in highlight for s in ['fixedCheck','83.49765370','weekly','%%DATA%%','%%LOGIC%%'])
start=r"""<script>
(()=>{
 const gid=id=>document.getElementById(id), q=key=>document.querySelector(key), count=key=>document.querySelectorAll(key).length;
 const ok=(b,t)=>{if(!b)throw Error(t)};
 const txt=id=>gid(id).innerText;
 const selectValue=(id,val)=>{gid(id).value=val;gid(id).dispatchEvent(new Event('change',{bubbles:true}))};
 const verify=id=>ok(txt(id).length>5&&!/NaN|undefined|Infinity/.test(txt(id)),id+' content '+txt(id).slice(0,40));
 try{
"""
brief=r"""
 for (const el of document.querySelectorAll('details')) el.open=true;
 for(const id of ['term','timing','temp','gapTable','arrivalNote','recovery','rateRows'])verify(id);
 ok(txt('term').includes('85.75%')&&txt('term').includes('3.258'),'dev');
 ok(txt('gateSummary').includes('0.00016')&&txt('gateSummary').includes('0.00011498')&&txt('gateSummary').includes('0.00013733'),'P3 visible by main table');
 q('#gateStep [data-slot="1"]').click();
 ok(txt('caseInfo').includes('0.00013733')&&txt('caseInfo').includes('0.00002235')&&txt('caseInfo').includes('386'),'second decision');
 q('#gateStep [data-slot="0"]').click();
 ok(count('.chart')===4&&count('#term .row')===5,'tables');
 ok(count('#rateRows .row')===3&&txt('rateRows').includes('85.71%'),'details');
 for(const id of ['protocolRows','chargeRows','penalty','caseInfo','limits'])verify(id);
 ok(txt('protocolRows').includes('85.43%')&&count('#protocolRows tbody tr')===4,'versions');
 ok(txt('caseInfo').includes('0.00002289')&&txt('caseInfo').includes('0.00011498')&&txt('caseInfo').includes('2270'),'worked example');
 ok(gid('tracePick').options.length===15,'conditions');
 let tested=0;
 const examples=JSON.parse(gid('payload').textContent).audit.examples;
 for(let i=0;i<15;i++){selectValue('tracePick',String(i));verify('caseInfo');ok(count('#caseInfo tbody tr')===3,'three decisions');
   for(const [j,x] of examples[i].rows[2].entries()){
     q('#gateStep [data-slot="'+j+'"]').click();
     const cost=0.00016*(Math.log((x.d+2)/(x.d+1))+(3*x.h+2)*Math.log(2048)/2)/2048;
     ok(Math.abs(cost-x.fee)<1e-11&&txt('caseInfo').includes(cost.toFixed(8))&&txt('caseInfo').includes(x.g.toFixed(8)),'case '+i+' / '+j);
     ok(x.take===(x.g>cost)&&txt('caseInfo').includes(x.take?'接受扩维':'保留原结构'),'verdict '+i+' / '+j);
     tested++;
   }
 }
 ok(tested===27,'27 real applications');
 selectValue('tracePick','0');
 ok(txt('chargeRows').includes('0.00366043')&&txt('chargeRows').includes('0.00732024'),'P3 fee');
 q('[data-arm="fixedDev"]').click();
 ok(txt('gateSummary').includes('跳过验收')&&txt('gateSummary').includes('实际罚分为 0')&&!txt('gateSummary').includes('0.00016'),'forced gate');
 ok(q('#protocolRows th.focus').innerText.includes('固定'),'highlight fixed');
 ok(txt('term').includes('87.07%')&&txt('term').includes('1650'),'fixed');
 q('[data-arm="dev"]').click();
 ok(txt('gateSummary').includes('0.00016'),'P3 switchback');
 ok(txt('term').includes('85.75%')&&!txt('term').includes('87.07%'),'switchBack');
 ok(txt('recovery').includes('9 / 18')&&txt('recovery').includes('50.00%'),'recovery');
 q('[data-rate="overlap"]').click();
 ok(txt('recovery').includes('46.15%')&&txt('recovery').includes('6 / 13'),'common');
 q('[data-rate="rates"]').click();
 let name='';
 HTMLAnchorElement.prototype.click=function(){name=this.download};
 gid('rulesExport').click();ok(name==='EMA_R_protocols.csv','settings');
 gid('download').click();ok(name==='EMA_R_highlights.csv','export');
 ok(document.body.scrollWidth<=document.body.clientWidth+1,'page width '+document.body.scrollWidth);
 for (const el of document.querySelectorAll('.gridtable,.chart,.fraction,.hero,.row,.study-table,.demo,.logic,.method-pair,.case-nums,.eq,select'))ok(el.scrollWidth<=el.clientWidth+2,'overflow '+el.className+' '+el.scrollWidth+' / '+el.clientWidth);
"""
full=r"""
 verify('view');ok(count('#tabs button')===7,'tabs');
 for(const id of [0,1,2,3,4,5,6]){
   q('[data-page="'+id+'"]').click(); verify('view');
   ok(q('[data-page="'+id+'"]').classList.contains('active')||gid('view').innerText.length>100,'nav'+id);
 }
 ok(gid('rdata')&&gid('rExample').options.length===120,'120 matched transitions');
 for(const ds of ['controlled','dsprites','shapes3d','cifar']){
  selectValue('rdata',ds);
  ok(gid('rExample').options.length===(ds==='controlled'?48:24),'count '+ds);
  for(const h of ['1','2','5']){selectValue('th',h);verify('view');ok(q('#curve svg'),'measured series')}
 }
 q('[data-page="5"]').click();
 q('[data-go="otherMode"]').click();
 ok(txt('view').includes('87.07'),'fixedDev toggle');verify('view');
"""
end=r"""
 const w=document.body.clientWidth;
 document.body.innerHTML='<div>UI_OK '+w+'</div>';
 }catch(e){document.body.innerHTML='<div>UI_ERROR '+e.message+' '+e.stack.slice(0,150)+'</div>'}
})();
</script>"""
browser='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
errors=[]
with TemporaryDirectory()as tmp:
 d=Path(tmp)
 for file,script,width in [('index',brief,1210),('index',brief,390),('full',full,1210)]:
  label=file+'_'+str(width)
  html=(root/(file+'.html')).read_text()
  p=d/(label+'.html')
  p.write_text(html.replace('</body>',start+script+end+'</body>').replace('</head>','<style>body{max-width:'+str(width)+'px}</style></head>'))
  r=subprocess.run([browser,'--user-data-dir='+str(d/label),'--headless','--no-first-run','--disable-background-networking','--disable-sync','--no-default-browser-check','--disable-gpu','--disable-extensions','--disable-component-update','--window-size='+str(width)+',1000','--dump-dom',p.as_uri()],capture_output=True,timeout=60)
  z=r.stdout.decode()
  print(label,r.returncode,z[-300:],flush=True)
  if 'UI_OK ' not in z[-280:] or (r.returncode and b'Teardown watchdog expired' not in r.stderr):
   errors.append(label);print(r.stderr.decode()[-200:])
assert not errors,errors
