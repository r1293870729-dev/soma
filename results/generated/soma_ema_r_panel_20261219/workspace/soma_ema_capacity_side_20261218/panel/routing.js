const routes=['short','curves','end','coverage','edit','compare','rates'];
const parseHash=()=>{
 const k=location.hash.slice(1);
 if(k==='fixed'){S.when='fixedDev';S.tab=5}
 else if(k==='dev'){S.when='dev';S.tab=5}
 else if(routes.includes(k))S.tab=routes.indexOf(k)
}
function navigate(n){
 S.tab=n;
 if(location.hash!=='#'+routes[n]){try{history.replaceState(null,'','#'+routes[n])}catch{}}
 render();window.scrollTo(0,0);
}
G('tabs').innerHTML=[5,0,1,2,3,4,6].map(i=>`<button type="button" data-page="${i}">${tabs[i]}</button>`).join('');
G('view').addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b)return;
 if(b.dataset.domain){
   S.homeDS=b.dataset.domain;render();
   G('view').querySelector('[data-go="top"]').focus({preventScroll:true});
   G('homeDetail').scrollIntoView({block:'start'});return
 }
 if(b.dataset.batch||b.dataset.go==='otherMode'){
  S.when=b.dataset.batch||(forced(S.when)?isDev(S.when)?'dev':'used':isDev(S.when)?'fixedDev':'fixedCheck');
  render();return
 }
 const code=b.dataset.go;
 if(code==='top'){G('view').querySelector('[data-domain="'+S.homeDS+'"]').focus({preventScroll:true});window.scrollTo(0,0);return}
 if(code==='adaptive'){Object.assign(S,{ds:'controlled',fin:'adaptive',endwait:100});navigate(2)}
 if(code==='cov'){Object.assign(S,{cdelay:0,horizon:200,span2:200});navigate(3)}
 if(code==='recover'){Object.assign(S,{rd:S.homeDS,st:isWindow(S.when)?S.when:'2'});navigate(1)}
 if(code==='rates'){Object.assign(S,{rphase:'all',rdata:'all',th:2,onlyDrop:'all'});navigate(6)}
 if(code==='toCurves'){
  const z=D.episodes.find(r=>r.id===G('rExample')?.value);
  Object.assign(S,{rd:z?.d||(S.rdata==='all'?'controlled':S.rdata),st:z?String(z.j):S.rphase==='3'?'3':'2'});navigate(1)
 }
});
G('tabs').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;navigate(+b.dataset.page)});
window.addEventListener('hashchange',()=>{parseHash();render();window.scrollTo(0,0)});
parseHash();

