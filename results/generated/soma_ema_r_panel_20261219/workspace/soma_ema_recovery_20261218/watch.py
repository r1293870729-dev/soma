from assets import *
from summarize import summarize
last=None
while True:
 key=tuple(sum((ROOT/d/group_id(c)/'done.json').is_file()for c in plan()['cases'])for d in ('raw','score'))+tuple((ROOT/n).stat().st_mtime for n in ('base.html','panel.js','curves.js'))
 if key!=last:
  summarize()
  last=key
 if key[1]==len(plan()['cases']):break
 time.sleep(60)
log('Summary complete')

