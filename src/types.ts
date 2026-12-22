// What you send and what you get back, with the names the OpenAI API specification uses.

export type Effort = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
type ToolChoice = "auto" | "none" | "required" | { type: string; name?: string; function?: { name: string } };

interface CommonParams {
  model: string;
  parallel_tool_calls?: boolean | null;
  temperature?: number | null;
  top_p?: number | null;
  top_logprobs?: number | null;
  tool_choice?: ToolChoice;
  metadata?: Record<string, string> | null;
  store?: boolean | null;
  /** Options that aren't in the OpenAI spec, such as vLLM's own. */
  extra_body?: Record<string, unknown>;
}

export interface FunctionTool {
  type: "function";
  name: string;
  description?: string | null;
  /** A JSON schema. */
  parameters: Record<string, unknown> | null;
  strict: boolean | null;
}

export interface WebSearchTool {
  type: "web_search";
  search_context_size?: "low" | "medium" | "high";
  filters?: { allowed_domains?: string[] | null } | null;
  user_location?: { type?: "approximate"; country?: string | null; region?: string | null; city?: string | null; timezone?: string | null } | null;
}

export type TextFormat =
  | { type: "text" }
  | { type: "json_object" }
  | { type: "json_schema"; name: string; schema: Record<string, unknown>; description?: string; strict?: boolean | null };

export interface ResponseParams extends CommonParams {
  /** Text, or a list of items to continue a conversation or return a function's result. */
  input: string | InputItem[];
  instructions?: string | null;
  max_output_tokens?: number | null;
  max_tool_calls?: number | null;
  reasoning?: { effort?: Effort | null; summary?: "auto" | "concise" | "detailed" | null } | null;
  text?: { format?: TextFormat; verbosity?: "low" | "medium" | "high" | null };
  tools?: (FunctionTool | WebSearchTool)[];
  include?: string[] | null;
}

export type InputItem =
  | { type?: "message"; role: "user" | "assistant" | "system" | "developer"; content: string | { type: "input_text"; text: string }[] }
  | { type: "function_call_output"; call_id: string; output: string }
  | OutputItem;

export interface Annotation {
  type: "url_citation";
  url: string;
  title: string;
  start_index: number;
  end_index: number;
}

export interface Logprob {
  token: string;
  logprob: number;
  bytes: number[] | null;
  top_logprobs: { token: string; logprob: number; bytes: number[] | null }[];
}

export interface OutputText {
  type: "output_text";
  text: string;
  annotations: Annotation[];
  logprobs: Logprob[] | null;
}

type Status = "in_progress" | "completed" | "incomplete";

export interface OutputMessage {
  type: "message";
  id: string;
  role: "assistant";
  status: Status;
  content: (OutputText | { type: "refusal"; refusal: string })[];
}

export interface Reasoning {
  type: "reasoning";
  id: string;
  summary: { type: "summary_text"; text: string }[];
  content?: { type: "reasoning_text"; text: string }[];
  status?: Status;
}

export interface FunctionCall {
  type: "function_call";
  id?: string;
  call_id: string;
  name: string;
  /** JSON. */
  arguments: string;
  status?: Status;
}

export interface WebSearchCall {
  type: "web_search_call";
  id: string;
  status: Status | "searching" | "failed";
  action?: { type: string; query?: string; queries?: string[]; url?: string | null; sources?: { type: "url"; url: string }[] };
}

export type OutputItem = OutputMessage | Reasoning | FunctionCall | WebSearchCall;

export interface Response {
  id: string;
  object: "response";
  created_at: number;
  status?: "completed" | "failed" | "in_progress" | "cancelled" | "queued" | "incomplete";
  model: string;
  output: OutputItem[];
  /** The answer as plain text, without thinking or calls. */
  output_text: string;
  usage?: {
    input_tokens: number;
    input_tokens_details: { cached_tokens: number };
    output_tokens: number;
    output_tokens_details?: { reasoning_tokens: number };
    total_tokens: number;
  } | null;
  error: { code: string; message: string } | null;
  incomplete_details: { reason?: string } | null;
}

interface Event<Type extends string> {
  type: Type;
  sequence_number?: number;
}
interface Part {
  item_id: string;
  output_index: number;
  content_index: number;
}

/** One step of a streamed answer. The one with the answer's text is response.output_text.delta. */
export type ResponseEvent =
  | (Event<"response.created" | "response.in_progress" | "response.completed" | "response.incomplete" | "response.failed"> & { response: Response })
  | (Event<"response.output_item.added" | "response.output_item.done"> & { output_index: number; item: OutputItem })
  | (Event<"response.output_text.delta" | "response.reasoning_text.delta"> & Part & { delta: string })
  | (Event<"response.output_text.done" | "response.reasoning_text.done"> & Part & { text: string })
  | (Event<"response.content_part.added" | "response.content_part.done"> & Part & { part: OutputText })
  | (Event<"response.output_text.annotation.added"> & Part & { annotation_index: number; annotation: Annotation })
  | (Event<"response.function_call_arguments.delta"> & { item_id: string; output_index: number; delta: string })
  | (Event<"response.function_call_arguments.done"> & { item_id: string; output_index: number; arguments: string })
  | (Event<"response.web_search_call.in_progress" | "response.web_search_call.searching" | "response.web_search_call.completed"> & { item_id: string; output_index: number });

export interface ToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

export type ChatMessageParam =
  | { role: "system" | "developer" | "user"; content: string | { type: "text"; text: string }[] }
  | { role: "assistant"; content?: string | null; tool_calls?: ToolCall[] | null }
  | { role: "tool"; tool_call_id: string; content: string };

export interface ChatParams extends CommonParams {
  messages: ChatMessageParam[];
  reasoning_effort?: Effort | null;
  max_completion_tokens?: number | null;
  response_format?:
    | { type: "text" }
    | { type: "json_object" }
    | { type: "json_schema"; json_schema: { name: string; schema?: Record<string, unknown>; description?: string; strict?: boolean | null } };
  tools?: { type: "function"; function: { name: string; description?: string; parameters?: Record<string, unknown>; strict?: boolean | null } }[];
  web_search_options?: Omit<WebSearchTool, "type" | "filters">;
  presence_penalty?: number | null;
  frequency_penalty?: number | null;
  logit_bias?: Record<string, number> | null;
  logprobs?: boolean | null;
  seed?: number | null;
  stop?: string | string[] | null;
  stream_options?: { include_usage?: boolean } | null;
}

export type FinishReason = "stop" | "length" | "tool_calls" | "content_filter";
type ChatLogprobs = { content: Logprob[] | null } | null;

export interface ChatUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  completion_tokens_details?: { reasoning_tokens?: number };
}

export interface ChatCompletion {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: {
    index: number;
    message: { role: "assistant"; content: string | null; refusal?: string | null; tool_calls?: ToolCall[] | null };
    finish_reason: FinishReason;
    logprobs?: ChatLogprobs;
  }[];
  usage?: ChatUsage | null;
}

/** One part of a streamed answer. `choices` is empty in the one that only has the usage. */
export interface ChatChunk {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: {
    index: number;
    delta: {
      role?: string;
      content?: string | null;
      refusal?: string | null;
      /** Join the arguments of the parts that share an index. */
      tool_calls?: { index: number; id?: string; type?: "function"; function?: { name?: string; arguments?: string } }[];
    };
    finish_reason?: FinishReason | null;
    logprobs?: ChatLogprobs;
  }[];
  usage?: ChatUsage | null;
}

export interface Model {
  id: string;
  object: "model";
  created: number;
  owned_by: string;
}
