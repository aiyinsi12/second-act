import { useEffect, useRef, useState } from 'react';
import { CheckCircle2, KeyRound, PlugZap, Trash2 } from 'lucide-react';
import { request, write } from './api';
import { ErrorNotice, Loading } from './components';
import type { ModelProvider, ModelSettings } from './types';

const defaults = {
  provider:'local_first' as ModelProvider,
  base_url:'https://dashscope.aliyuncs.com/compatible-mode/v1',chat_model:'qwen3.8-max-0902',
  ollama_base_url:'http://127.0.0.1:11434',ollama_model:'qwen3.5:4b',embedding_model:'BAAI/bge-m3',
};
const providerNames:Record<ModelProvider,string> = {ollama:'仅本地 Ollama',openai:'仅云端 Qwen',local_first:'本地优先，云端兜底'};
const connectionNames:Record<string,string> = {untested:'尚未测试',unconfigured:'尚未配置',connected:'连接正常',failed:'连接失败'};

export function Settings({settings,refresh}:{settings:ModelSettings|null;refresh:()=>void}) {
  const [form,setForm]=useState(defaults);
  const [key,setKey]=useState('');
  const [busy,setBusy]=useState('');
  const [error,setError]=useState('');
  const [notice,setNotice]=useState('');
  const [remove,setRemove]=useState(false);
  const initialized=useRef(false);
  useEffect(()=>{
    if(settings&&!initialized.current){
      setForm({provider:settings.provider,base_url:settings.base_url,chat_model:settings.chat_model,
        ollama_base_url:settings.ollama_base_url,ollama_model:settings.ollama_model,embedding_model:'BAAI/bge-m3'});
      initialized.current=true;
    }
  },[settings]);
  async function save(){
    setBusy('save');setError('');setNotice('');
    try {
      await write('/settings/model',{...form,api_key:key||undefined},'PUT');
      setKey('');setNotice('设置已保存。可以测试当前模式的生成模型和本地检索模型。');refresh();
    } catch(e){setError((e as Error).message);} finally{setBusy('');}
  }
  async function test(){
    setBusy('test');setError('');setNotice('');
    try {
      const result=await write<{ok:boolean;chat_ok:boolean;embedding_ok:boolean;dimensions:number;providers:Record<string,boolean>}>('/settings/model/test',{});
      if(!result.ok||!result.chat_ok||!result.embedding_ok)throw new Error('生成或本地检索模型尚未通过验证。');
      const tested=Object.keys(result.providers??{}).map(name=>name==='ollama_ok'?'本地 Ollama':'云端 Qwen').join('、');
      setNotice(`连接测试通过：${tested}，本地 BGE-M3 ${result.dimensions} 维。`);
    } catch(e){setError((e as Error).message);} finally{setBusy('');refresh();}
  }
  async function removeKey(){
    setBusy('remove');setError('');setNotice('');
    try {await request('/settings/model/key',{method:'DELETE'});setKey('');setRemove(false);setNotice('云端密钥已移除。');refresh();}
    catch(e){setError((e as Error).message);} finally{setBusy('');}
  }
  const edited=!!settings&&(form.provider!==settings.provider||form.base_url!==settings.base_url||
    form.chat_model!==settings.chat_model||form.ollama_base_url!==settings.ollama_base_url||
    form.ollama_model!==settings.ollama_model||!!key);
  const missingRequiredKey=settings?.provider==='openai'&&!settings.has_api_key;
  return <div className="settings-layout">
    <section className="panel settings-form">
      <div className="section-heading"><h2>生成与检索模型</h2><KeyRound size={21}/></div>
      <p className="muted">选择本地生成、云端生成，或本地优先的自动兜底模式。</p>
      {error&&<ErrorNotice message={error}/>}
      {notice&&<div className="notice success" role="status"><CheckCircle2 size={18}/>{notice}</div>}
      <form onSubmit={event=>{event.preventDefault();void save();}}>
        <label className="field"><span>生成模式</span>
          <select disabled={!!busy} value={form.provider} onChange={event=>setForm({...form,provider:event.target.value as ModelProvider})}>
            {Object.entries(providerNames).map(([id,name])=><option key={id} value={id}>{name}</option>)}
          </select>
          <small>{form.provider==='local_first'?'本地服务故障且尚未输出文字时使用云端；出题不合格时允许第二次调用云端。':
            form.provider==='ollama'?'问答与出题只调用本地 Ollama。':'问答与出题调用所配置的云端模型。'}</small>
        </label>
        <label className="field"><span>Ollama 服务地址</span><input disabled={!!busy} required type="url"
          value={form.ollama_base_url} onChange={event=>setForm({...form,ollama_base_url:event.target.value})}/>
          <small>此地址由后端访问。本机 uv 虚拟环境中的后端连接桌面 Ollama，默认 http://127.0.0.1:11434。</small>
        </label>
        <label className="field"><span>本地生成模型</span><input disabled={!!busy} required value={form.ollama_model}
          onChange={event=>setForm({...form,ollama_model:event.target.value})}/><small>默认 qwen3.5:4b，需在桌面 Ollama 中拉取对应模型。</small></label>
        <label className="field"><span>云端服务地址</span><input disabled={!!busy} required type="url" value={form.base_url}
          onChange={event=>setForm({...form,base_url:event.target.value})}/></label>
        <label className="field"><span>云端生成模型</span><input disabled={!!busy} required value={form.chat_model}
          onChange={event=>setForm({...form,chat_model:event.target.value})}/><small>默认 qwen3.8-max-0902。</small></label>
        <label className="field"><span>云端 API 密钥</span><input disabled={!!busy} type="password" autoComplete="off" spellCheck={false}
          value={key} placeholder={settings?.has_api_key?'已保存；留空保留原密钥':'仅云端调用需要密钥'} onChange={event=>setKey(event.target.value)}/>
          <small>密钥仅提交到后端本地保存；浏览器不持久化，读取接口不回显。</small></label>
        <label className="field"><span>本地检索模型</span><input readOnly value="BGE-M3 · 1024 维"/>
          <small>资料向量在本地生成，存入 Milvus；检索候选由本地 Reranker 重排。</small></label>
        <button className="primary" disabled={!!busy}>{busy==='save'?'正在保存…':'保存设置'}</button>
      </form>
    </section>
    <aside className="settings-aside">
      <section className="panel connection-panel">
        <div className="section-heading"><h2>连接状态</h2><PlugZap size={21}/></div>
        <dl>
          <div><dt>当前模式</dt><dd>{settings?providerNames[settings.provider]:'—'}</dd></div>
          <div><dt>云端密钥</dt><dd>{settings?.has_api_key?'已配置':'尚未配置'}</dd></div>
          <div><dt>服务状态</dt><dd>{connectionNames[settings?.connection_status??'untested']??settings?.connection_status}</dd></div>
          <div><dt>本地模型文件</dt><dd>{settings?.local_models?.models_present?'已就绪':'等待准备'}</dd></div>
          <div><dt>向量维度</dt><dd>{settings?.embedding_dimensions??'—'}</dd></div>
        </dl>
        {settings?.last_error&&<p className="inline-error">最近错误：{settings.last_error}</p>}
        <button className="secondary full" disabled={!!busy||!settings||!!missingRequiredKey||edited} onClick={()=>void test()}>
          <PlugZap size={16}/>{busy==='test'?'正在测试…':'测试当前生成模式'}
        </button>
        <p className="muted">{edited?'请先保存修改再测试。':'首次调用本地模型需要加载权重，测试可能耗时较长。'}</p>
        {busy==='test'&&<Loading text="正在验证生成模型与本地向量…"/>}
      </section>
      <section className="panel key-controls"><h2>云端密钥管理</h2>
        <p className="muted">密钥用于云端模式及云端兜底。</p>
        {remove?<div className="delete-confirm"><span>确认移除本地保存的云端密钥？</span>
          <button className="danger-button" disabled={!!busy} onClick={()=>void removeKey()}>确认移除</button>
          <button className="secondary" onClick={()=>setRemove(false)}>取消</button></div>:
          <button className="secondary danger" disabled={!!busy||!settings?.has_api_key} onClick={()=>setRemove(true)}><Trash2 size={16}/>移除密钥</button>}
      </section>
    </aside>
  </div>;
}
