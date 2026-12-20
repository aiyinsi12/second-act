import { useCallback, useEffect, useRef, useState } from 'react';
import { BookOpen, CalendarDays, ChevronRight, ClipboardCheck, FolderOpen, Menu, MessageSquare, Settings2, X } from 'lucide-react';
import { request } from './api';
import { ErrorNotice, SourcePanel } from './components';
import type { Citation, Material, ModelSettings } from './types';
import { Today } from './Today';
import { Materials } from './Materials';
import { Chat } from './Chat';
import { Quizzes } from './Quizzes';
import { WrongBook } from './WrongBook';
import { Settings } from './Settings';
export type Page = 'today'|'materials'|'chat'|'quiz'|'wrong'|'settings';
const navigation = [
  {id:'today',label:'今日学习',icon:CalendarDays,description:'从一个小目标开始，完成一次学习闭环。'},
  {id:'materials',label:'学习资料',icon:FolderOpen,description:'把知识留在这里，每次回答都有据可查。'},
  {id:'chat',label:'学习问答',icon:MessageSquare,description:'围绕你的资料提问，理解知识背后的逻辑。'},
  {id:'quiz',label:'练习测验',icon:ClipboardCheck,description:'用一次练习，检查真正掌握了多少。'},
  {id:'wrong',label:'错题复习',icon:BookOpen,description:'回到薄弱的知识点，直到理解并掌握。'},
  {id:'settings',label:'模型设置',icon:Settings2,description:'连接你的模型服务，开启资料检索与智能练习。'},
] as const;
function initialPage():Page {const value=location.hash.slice(1);return navigation.some(n=>n.id===value)?value as Page:'today';}
export function App() {
  const [page,setPage]=useState<Page>(initialPage);
  const [mobile,setMobile]=useState(false);
  const [materials,setMaterials]=useState<Material[]>([]);
  const [settings,setSettings]=useState<ModelSettings|null>(null);
  const [error,setError]=useState('');
  const [sources,setSources]=useState<Citation[]|null>(null);
  const [version,setVersion]=useState(0);
  const heading=useRef<HTMLHeadingElement>(null);
  const refresh=useCallback(()=>setVersion(v=>v+1),[]);
  const loadShared=useCallback(async()=>{
    const results=await Promise.allSettled([request<{items:Material[]}>('/materials'),request<ModelSettings>('/settings/model')]);
    if(results[0].status==='fulfilled')setMaterials(results[0].value.items);
    if(results[1].status==='fulfilled')setSettings(results[1].value);
    const failed=results.find(r=>r.status==='rejected');
    setError(failed?.status==='rejected'?String(failed.reason.message):'');
  },[]);
  useEffect(()=>{void loadShared();},[version,loadShared]);
  useEffect(()=>{const listener=()=>{setPage(initialPage());setMobile(false);setSources(null);};window.addEventListener('hashchange',listener);return()=>window.removeEventListener('hashchange',listener);},[]);
  useEffect(()=>{heading.current?.focus({preventScroll:true});},[page]);
  const go=(next:Page)=>{location.hash=next;setPage(next);setMobile(false);setSources(null);window.scrollTo(0,0);};
  const selected=navigation.find(n=>n.id===page)!;
  const generationConfigured=!!settings&&(settings.provider!=='openai'||settings.has_api_key);
  return <div className="app-shell"><a className="skip-link" href="#main">跳到主要内容</a>
    <div className="mobile-top"><a className="brand" href="#today"><span className="brand-mark">A</span>ActFrist</a><button className="icon-button" aria-label={mobile?'关闭导航':'打开导航'} aria-expanded={mobile} onClick={()=>setMobile(!mobile)}>{mobile?<X/>:<Menu/>}</button></div>
    {mobile&&<button className="nav-scrim" aria-label="关闭导航" onClick={()=>setMobile(false)}/>}
    <aside className={`sidebar ${mobile?'open':''}`}><a className="brand" href="#today"><span className="brand-mark">A</span><span>ActFrist<small>让每次学习都有进展</small></span></a><nav aria-label="主导航">{navigation.map(n=><a key={n.id} href={`#${n.id}`} className={page===n.id?'active':''} aria-current={page===n.id?'page':undefined} onClick={()=>go(n.id)}><n.icon size={19}/><span>{n.label}</span>{page===n.id&&<ChevronRight className="nav-chevron" size={14}/>}</a>)}</nav><div className="sidebar-bottom"><span className={`connection-dot ${generationConfigured?'configured':''}`}/><div>{generationConfigured?'生成模式已配置':'等待生成配置'}<small>{settings?.connection_status==='connected'?'生成与检索连接正常':'连接状态请在设置中测试'}</small></div></div></aside>
    <main id="main" className="main"><header className="page-header"><div><h1 ref={heading} tabIndex={-1}>{selected.label}</h1><p>{selected.description}</p></div><span className="date-label">{new Date().toLocaleDateString('zh-CN',{month:'long',day:'numeric',weekday:'long'})}</span></header>
      {error&&<ErrorNotice message={error} action={<button className="text-button" onClick={()=>void loadShared()}>重新连接</button>}/>}
      {settings?.provider==='openai'&&!settings.has_api_key&&page!=='settings'&&<div className="notice"><Settings2 size={18}/><div>云端模式尚未配置密钥。资料与本地索引可使用；生成问答或练习时，请填写密钥或选择本地模式。<button className="text-button" onClick={()=>go('settings')}>前往设置 <ChevronRight size={14}/></button></div></div>}
      {page==='today'&&<Today version={version} go={go}/>}
      {page==='materials'&&<Materials items={materials} refresh={refresh} openSources={setSources}/>}
      {page==='chat'&&<Chat materials={materials} refresh={refresh} openSources={setSources}/>}
      {page==='quiz'&&<Quizzes materials={materials} refresh={refresh} openSources={setSources}/>}
      {page==='wrong'&&<WrongBook refresh={refresh} openSources={setSources}/>}
      {page==='settings'&&<Settings settings={settings} refresh={refresh}/>}
      <footer className="app-footer">ActFrist <span>理解 · 练习 · 复习</span></footer>
    </main><SourcePanel items={sources} onClose={()=>setSources(null)}/>
  </div>;
}
