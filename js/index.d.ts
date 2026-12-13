import type { ChildProcess } from "node:child_process";

export declare const PACKAGE_NAME: string;
export declare const VERSION: string;
export declare const PACKAGE_ROOT: string;

export interface PythonProbe {
  python: string;
  version: string;
  mlx: string | null;
  numpy: boolean;
  tokenizers: boolean;
  jinja2: boolean;
}

export interface ResolvedPython {
  python: string;
  probe: PythonProbe;
  ready: boolean;
}

export interface DoctorReport {
  package: string;
  version: string;
  packageRoot: string;
  platform: NodeJS.Platform;
  arch: string;
  appleSilicon: boolean;
  uvAvailable: boolean;
  uvPath: string | null;
  managedVenvPath: string;
  managedVenvExists: boolean;
  python: string | null;
  pythonVersion: string | null;
  mlxVersion: string | null;
  numpyAvailable: boolean;
  tokenizersAvailable: boolean;
  jinja2Available: boolean;
  ready: boolean;
  error: string | null;
}

export interface SetupRuntimeOptions {
  python?: string;
  venvDir?: string;
  withTorch?: boolean;
  usePip?: boolean;
  force?: boolean;
  stdio?: "inherit" | "pipe" | "ignore";
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | string;
  content: string | Array<{ type: string; text?: string }>;
}

export interface CompletionUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  prompt_tokens_details?: {
    cached_tokens: number;
  };
}

export interface ChatCompletionRequest {
  model?: string;
  messages: ChatMessage[];
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  top_p?: number;
  top_k?: number;
  seed?: number;
  stop?: string | string[];
  repetition_penalty?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  stream_options?: { include_usage?: boolean };
  role_mapping?: Record<string, string>;
  chat_template_kwargs?: Record<string, unknown>;
}

export interface ChatCompletionResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: { role: "assistant"; content: string };
    finish_reason: "stop" | "length" | null;
  }>;
  usage: CompletionUsage;
}

export interface ChatCompletionChunk {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    delta: { role?: "assistant"; content?: string };
    finish_reason: "stop" | "length" | null;
  }>;
  usage?: CompletionUsage;
}

export interface TextCompletionRequest {
  model?: string;
  prompt: string;
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  top_p?: number;
  top_k?: number;
  seed?: number;
  stop?: string | string[];
  repetition_penalty?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  stream_options?: { include_usage?: boolean };
}

export interface TextCompletionResponse {
  id: string;
  object: "text_completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    text: string;
    finish_reason: "stop" | "length" | null;
  }>;
  usage: CompletionUsage;
}

export interface TextCompletionChunk {
  id: string;
  object: "text_completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    text: string;
    finish_reason: "stop" | "length" | null;
  }>;
  usage?: CompletionUsage;
}

export interface ModelsResponse {
  object: "list";
  data: Array<{
    id: string;
    object: "model";
    created: number;
    owned_by: string;
  }>;
}

export interface ClientOptions {
  baseUrl?: string;
  model?: string;
  apiKey?: string;
}

export interface xLSTMClient {
  readonly baseUrl: string;
  readonly apiBase: string;
  health(signal?: AbortSignal): Promise<{ status: string; model: string }>;
  listModels(signal?: AbortSignal): Promise<ModelsResponse>;
  chatCompletion(
    params: ChatCompletionRequest,
    signal?: AbortSignal,
  ): Promise<ChatCompletionResponse>;
  streamChatCompletion(
    params: ChatCompletionRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<ChatCompletionChunk, void, void>;
  completion(
    params: TextCompletionRequest,
    signal?: AbortSignal,
  ): Promise<TextCompletionResponse>;
  streamCompletion(
    params: TextCompletionRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<TextCompletionChunk, void, void>;
}

export interface StartServerOptions {
  model: string;
  host?: string;
  port?: number;
  modelId?: string;
  chatTemplate?: string;
  prefetch?: "background" | "blocking" | "none";
  loadWorkers?: number;
  maxTokens?: number;
  maxTokensCap?: number;
  repetitionPenalty?: number;
  stop?: string[];
  stopTokenIds?: number[];
  cacheSessions?: number;
  corsOrigin?: string;
  logLevel?: "DEBUG" | "INFO" | "WARNING" | "ERROR";
  python?: string;
  env?: Record<string, string>;
  timeoutMs?: number;
  onLog?: (chunk: string) => void;
}

export interface ServerHandle {
  readonly baseUrl: string;
  readonly apiBase: string;
  readonly process: ChildProcess;
  readonly client: xLSTMClient;
  close(): Promise<void>;
}

export interface GenerateOptions {
  model: string;
  prompt?: string;
  info?: boolean;
  maxTokens?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  repetitionPenalty?: number;
  stopTokenIds?: number[];
  prefetch?: "background" | "blocking" | "none";
  loadWorkers?: number;
  stream?: boolean;
  python?: string;
  env?: Record<string, string>;
  onStdout?: (chunk: string) => void;
}

export declare function isAppleSilicon(): boolean;
export declare function getManagedVenvDir(): string;
export declare function getManagedPythonPath(): string;
export declare function resolvePython(options?: { python?: string }): ResolvedPython;
export declare function doctor(options?: { python?: string }): DoctorReport;
export declare function setupRuntime(options?: SetupRuntimeOptions): Promise<DoctorReport>;
export declare function createClient(options?: ClientOptions): xLSTMClient;
export declare function startServer(options: StartServerOptions): Promise<ServerHandle>;
export declare function generate(options: GenerateOptions): Promise<string>;
