"""Offline diagnostic checks of selectors and local links in an isolated browser profile."""
from assets import *
from tempfile import TemporaryDirectory
import re,subprocess
html=(REPORT/'index.html').read_text()
for t in re.findall(r'href="([^"]+)"',html.split('<script')[0]):
 if t.startswith('#'):assert ('id="'+t[1:]+'"')in html,t
 else:assert (REPORT/t).is_file(),t
diagnostic="""<script>
{
 const gridCheck=[]
 const get=id=>document.getElementById(id)
 const change=(id,val)=>{get(id).value=val;get(id).onchange()}
 const check=(cond,label)=>{if(!cond)throw new Error(label)}
 const values=id=>Array.from(get(id).options,x=>x.value)
 try{
  function assertUI(id){const state=get(id).textContent;check(state.length>5&&!/NaN|undefined|Infinity/.test(state),id)}
  check(get('graph').querySelectorAll('polyline').length===3,'draw')
  check(get('cd').value==='cifar'&&get('cj').value==='3','initial')
  check(get('eventLegend').innerText.includes('12 次申请'),'event data')
  for(const b of get('windowSwitch').querySelectorAll('button')){
   b.click()
   check(get('overviewplot').querySelectorAll('.microline').length===15,'summary')
   for(const d of get('overviewplot').querySelectorAll('a')){d.click();check(get('cd').value===d.dataset.d,'scope')}
  }
  for(const n of values('batch')){change('batch',n);for(const v of values('source')){change('source',v);assertUI('previous');assertUI('oldall')}}
  for(const n of values('cd')){change('cd',n)
    for(const j of values('cj')){change('cj',j)
      for(const k of values('cy')){change('cy',k);assertUI('cursor');assertUI('dataGrid');assertUI('stageGrid')
      check(get('graph').querySelectorAll('circle').length>=33,'measurements')
      check(!/NaN|undefined/.test(get('graph').innerHTML),'svg')
      gridCheck.push(n+'/'+j+'/'+k)}
    }
    for(const k of values('cf')){change('cf',k);change('cs',values('cs')[1]);assertUI('cursor');assertUI('dataGrid')}
    change('cs','all')
  }
  for(const k of values('sd'))for(const h of values('threshold')){change('threshold',h);change('sd',k);assertUI('stateGrid')}
  for(const v of values('level')){change('level',v);assertUI('levelout')}
  if(get('xd')){for(const k of values('xd'))for(const j of values('xj'))for(const m of values('xm')){
    change('xd',k);change('xj',j);change('xm',m);assertUI('probeBreak')
   }}
  get('vis1').click();check(get('graph').querySelectorAll('polyline').length===2,'toggle')
  for(const pane of document.querySelectorAll('details'))pane.open=true
  check(document.querySelector('main').scrollWidth<=document.querySelector('main').clientWidth+3,'horizontal overflow')
  document.body.innerHTML='<div>UI_OK '+gridCheck.length+' chart combinations. Body width '+document.body.clientWidth+'</div>'
 }catch(e){document.body.innerHTML='<div>UI_ERROR '+e.message+' '+e.stack+'</div>'}
}
</script>"""
with TemporaryDirectory(dir=ROOT/'temp')as tmp:
 d=Path(tmp)
 p=d/'qa.html'
 p.write_text(html.replace('</body>',diagnostic+'</body>'))
 browser='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 for width in [1210,393]:
  p.write_text(html.replace('</body>',diagnostic+'</body>').replace('</head>',('<style>body{max-width:'+str(width)+'px}</style></head>')))
  r=subprocess.run([browser,'--user-data-dir='+str(d/str(width)),'--headless','--no-first-run','--disable-background-networking','--disable-sync','--no-default-browser-check','--disable-gpu','--disable-extensions','--disable-component-update','--window-size='+str(width)+',1000','--dump-dom',p.as_uri()],capture_output=True,timeout=60)
  z=r.stdout.decode()
  print('width',width,r.returncode,z[-310:],r.stderr.decode()[-140:])
  assert 'UI_OK 'in z[-310:] and (r.returncode==0 or (r.returncode==2 and b'Teardown watchdog expired'in r.stderr))

