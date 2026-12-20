export const API = '/api/v1';
export async function errorDetail(response: Response): Promise<string> {
  try { const data = await response.json(); return typeof data.detail === 'string' ? data.detail : `请求失败（${response.status}）`; }
  catch { return `请求失败（${response.status}）。请确认本地服务正在运行。`; }
}
export async function request<T>(path:string, init:RequestInit = {}):Promise<T> {
  let response:Response;
  try {response = await fetch(API + path, { ...init, headers: init.body instanceof FormData ? init.headers : {'Content-Type':'application/json',...init.headers} });}
  catch(error) {if(error instanceof DOMException && error.name==='AbortError') throw error; throw new Error('连接本地服务失败，请启动 ActFrist 服务后重试。');}
  if(!response.ok) throw new Error(await errorDetail(response));
  return response.json() as Promise<T>;
}
export function write<T>(path:string, body:unknown, method='POST') { return request<T>(path,{method,body:JSON.stringify(body)}); }
