export type Subject = 'python' | 'java' | 'ai';
export const subjects: {id: Subject; name: string}[] = [{id:'python',name:'Python'},{id:'java',name:'Java'},{id:'ai',name:'人工智能'}];
export interface Citation {id:string;material_id:string;material_name:string;subject:Subject;text:string;locator:string}
export interface Material {id:string;name:string;subject:Subject;status:'parsing'|'pending_embedding'|'ready'|'failed';chunk_count:number;indexed_count:number;created_at:string;error:string|null}
export interface Session {id:string;title:string;created_at:string;updated_at:string}
export interface Message {id:string;role:'user'|'assistant';content:string;status:'complete'|'interrupted'|'failed';citations:Citation[];created_at:string}
export interface Question {id:string;question:string;options:string[];citations:Citation[]}
export interface Quiz {id:string;title:string;subject:Subject;difficulty:string;created_at:string;questions:Question[]}
export interface QuizSummary {id:string;title:string;subject:Subject;difficulty:string;created_at:string;question_count:number}
export interface Attempt {id:string;quiz_id:string;correct:number;total:number;accuracy:number;results:{question_id:string;question:string;options:string[];selected:number|null;correct_index:number;correct:boolean;explanation:string;citations:Citation[]}[]}
export interface Wrong {id:string;question_id:string;question:string;subject:Subject;options:string[];selected:number|null;correct_index:number;explanation:string;citations:Citation[];wrong_count:number;mastered:boolean;updated_at:string}
export type ModelProvider = 'ollama'|'openai'|'local_first';
export interface ModelSettings {provider:ModelProvider;base_url:string;chat_model:string;ollama_base_url:string;ollama_model:string;embedding_model:string;embedding_dimensions:number;has_api_key:boolean;connection_status:string;last_error:string|null;local_models?:{models_present:boolean;device:string;encoder_loaded:boolean;reranker_loaded:boolean;classifier_loaded:boolean}}
export interface Stats {materials:number;faq_count:number;chunks:number;indexed_chunks:number;sessions:number;attempts:number;answered:number;correct:number;accuracy:number;unmastered:number;by_subject:{subject:Subject;answered:number;correct:number;accuracy:number}[];recent_activity:{id:string;title:string;correct:number;total:number;created_at:string}[]}
