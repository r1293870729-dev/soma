from assets import *
def render(newer=None):
 cfg=plan()
 prior=read(ROOT/'evidence/prior.json')
 v=dict(total=len(cfg['seeds'])*len(cfg['datasets']),prior=prior,newer=newer)
 js=(ROOT/'panel.js').read_text()
 if (ROOT/'curves.js').exists():js+='\n'+(ROOT/'curves.js').read_text()
 if newer and newer.get('complete') and (REPORT/'extra.json').exists():
  v['extra']=read(REPORT/'extra.json')
  js+='\n'+(ROOT/'extra.js').read_text()
 js+='\n'+(ROOT/'overview.js').read_text()
 html=(ROOT/'base.html').read_text().replace('@@DATA@@',json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')).replace('@@SCRIPT@@',js)
 for name in ['index.html']:
  p=REPORT/name;temp=p.with_suffix('.tmp');temp.write_text(html);temp.replace(p)
if __name__=='__main__':
 render(read(REPORT/'results.json')if (REPORT/'results.json').exists()else None)

