import { check } from "./spec.ts";
import type { ChatChunk, ChatCompletion, ChatParams, Model, Response as Answer, ResponseEvent, ResponseParams } from "./types.ts";

export type * from "./types.ts";

export const VERSION = "0.1.0";
const BASE_URL = "https://api.tensorai.co/v1";

/** What every failed request throws. */
export class TensorAIError extends Error {
  override name = "TensorAIError";
  /** Such as "rate_limit_exceeded". */
  code: string | undefined;
  /** The HTTP status, or undefined if the server didn't answer with an error. */
  status: number | undefined;
  /** The option at fault, if there is one. */
  param: string | undefined;

  constructor(message: string, { code, status, param, cause }: { code?: string; status?: number; param?: string; cause?: unknown } = {}) {
    super(status ? `${message} (status ${status})` : message, { cause });
    this.code = code;
    this.status = status;
    this.param = param;
  }
}

export interface ClientOptions {
  /** The default is TENSORAI_API_KEY. */
  apiKey?: string;
  /**
   * Any server that follows the OpenAI API specification, such as http://localhost:8000/v1. Without a
   * path, /v1 is added. The default is TENSORAI_BASE_URL, or else the TensorAI API.
   */
  baseURL?: string;
  /** The longest wait for an answer to start, in milliseconds. Node.js itself gives up after 5 minutes. */
  timeout?: number;
  /** How often a failed request is sent again. The default is 2. */
  maxRetries?: number;
  /** Sent with every request. */
  headers?: Record<string, string>;
  /** Replaces the built-in fetch. */
  fetch?: typeof fetch;
}

export interface RequestOptions {
  /** Stops the request, or its stream. */
  signal?: AbortSignal;
}

type Fields = Record<string, unknown>;

/** Calls the API. */
export class TensorAI {
  readonly baseURL: string;
  readonly responses: Responses;
  readonly chat: { completions: Completions };
  readonly models: Models;
  readonly #headers: Record<string, string>;
  readonly #options: ClientOptions;

  constructor(options: ClientOptions = {}) {
    const env: Record<string, string | undefined> = globalThis.process?.env ?? {};
    const key = (options.apiKey || env.TENSORAI_API_KEY || "").trim();
    let address = (options.baseURL || env.TENSORAI_BASE_URL || BASE_URL).trim().replace(/\/+$/, "");
    if (!key && address === BASE_URL) throw new TensorAIError("No API key. Set TENSORAI_API_KEY, or pass apiKey.", { code: "no_api_key" });
    if (!/^https?:\/\/[^/]/.test(address) || !URL.canParse(address)) {
      throw new TensorAIError(`The base URL must look like http://localhost:8000/v1, not "${address}".`, { code: "invalid_base_url" });
    }
    if (new URL(address).pathname === "/") address += "/v1";
    this.baseURL = address;
    this.#options = options;
    this.#headers = { "User-Agent": `tensorai-node/${VERSION}`, ...options.headers, ...(key && { Authorization: `Bearer ${key}` }) };
    this.responses = new Responses(this);
    this.chat = { completions: new Completions(this) };
    this.models = new Models(this);
  }

  /** @internal Sends a request, and again if that may help. */
  async send(method: string, path: string, body?: object, signal?: AbortSignal): Promise<Response> {
    const { fetch = globalThis.fetch, timeout = 600_000, maxRetries = 2 } = this.#options;
    const headers = { ...this.#headers, ...(body && { "Content-Type": "application/json" }) };
    for (let attempt = 0; ; attempt++) {
      let wait = Math.min(500 * 2 ** attempt, 8000) * (0.75 + Math.random() / 2);
      let error: TensorAIError;
      let again: boolean;
      const late = new AbortController();
      const timer = setTimeout(() => late.abort(), timeout);
      try {
        const response = await fetch(this.baseURL + path, {
          method,
          headers,
          body: body && JSON.stringify(body),
          // The API never redirects, so a redirect is a mistake in the address.
          redirect: "manual",
          signal: signal ? AbortSignal.any([signal, late.signal]) : late.signal,
        });
        if (response.ok) return response;
        const retryAfter = Number.parseFloat(response.headers.get("retry-after") ?? "");
        if (retryAfter >= 0) wait = retryAfter * 1000;
        error = fromStatus(response.status, await response.text());
        again = response.status === 408 || response.status === 429 || response.status >= 500;
      } catch (cause) {
        if (signal?.aborted) throw signal.reason;
        error = late.signal.aborted ? tooLate(cause) : fromConnection(cause);
        again = error.code !== "timeout";
      } finally {
        clearTimeout(timer);
      }
      if (!again || attempt >= maxRetries || wait > 60_000) throw error;
      await new Promise<void>((resolve, reject) => {
        const stop = () => {
          clearTimeout(sleep);
          reject(signal?.reason);
        };
        const sleep = setTimeout(() => {
          signal?.removeEventListener("abort", stop);
          resolve();
        }, wait);
        signal?.addEventListener("abort", stop, { once: true });
      });
    }
  }

  /** @internal Sends a request and checks its answer. */
  async get(method: string, path: string, shape: string, body?: object, signal?: AbortSignal): Promise<unknown> {
    const response = await this.send(method, path, body, signal);
    try {
      return decode(await response.text(), shape);
    } catch (error) {
      if (signal?.aborted) throw signal.reason;
      throw error instanceof TensorAIError ? error : fromConnection(error);
    }
  }
}

export default TensorAI;

/** An answer as it's written. Loop over it with `for await`. */
export type Stream<T> = AsyncGenerator<T, void, undefined>;

/** The Responses API: answers, with thinking, tools and web search. */
class Responses {
  readonly #client: TensorAI;
  constructor(client: TensorAI) {
    this.#client = client;
  }

  create(params: ResponseParams & { stream: true }, options?: RequestOptions): Promise<Stream<ResponseEvent>>;
  create(params: ResponseParams & { stream?: false }, options?: RequestOptions): Promise<Answer>;
  /** Returns the whole answer, or its events as they come with `stream: true`. */
  async create(params: ResponseParams & { stream?: boolean }, { signal }: RequestOptions = {}): Promise<Answer | Stream<ResponseEvent>> {
    const body = merge(params);
    if (params.stream) return read<ResponseEvent>(await this.#client.send("POST", "/responses", body, signal), "event", signal, last);
    const answer = withText((await this.#client.get("POST", "/responses", "response", body, signal)) as Answer);
    const error = failure(answer);
    if (error) throw error;
    return answer;
  }
}

/** The Chat Completions API. */
class Completions {
  readonly #client: TensorAI;
  constructor(client: TensorAI) {
    this.#client = client;
  }

  create(params: ChatParams & { stream: true }, options?: RequestOptions): Promise<Stream<ChatChunk>>;
  create(params: ChatParams & { stream?: false }, options?: RequestOptions): Promise<ChatCompletion>;
  /** Returns the whole answer, or its parts as they come with `stream: true`. */
  async create(params: ChatParams & { stream?: boolean }, { signal }: RequestOptions = {}): Promise<ChatCompletion | Stream<ChatChunk>> {
    const body = merge(params);
    if (params.stream) return read(await this.#client.send("POST", "/chat/completions", body, signal), "chunk", signal, () => false);
    return (await this.#client.get("POST", "/chat/completions", "completion", body, signal)) as ChatCompletion;
  }
}

class Models {
  readonly #client: TensorAI;
  constructor(client: TensorAI) {
    this.#client = client;
  }

  /** Every model the server can run. */
  async list({ signal }: RequestOptions = {}): Promise<Model[]> {
    return ((await this.#client.get("GET", "/models", "models", undefined, signal)) as { data: Model[] }).data;
  }

  async get(id: string, { signal }: RequestOptions = {}): Promise<Model> {
    return (await this.#client.get("GET", `/models/${encodeURIComponent(id)}`, "model", undefined, signal)) as Model;
  }
}

const merge = ({ extra_body, ...params }: { extra_body?: object }): object => ({ ...params, ...extra_body });

function withText(answer: Answer): Answer {
  // llama.cpp starts its streams without an output.
  const parts = (answer.output ??= []).flatMap((item) => (item.type === "message" ? item.content : []));
  answer.output_text = parts.map((part) => (part.type === "output_text" ? part.text : "")).join("");
  return answer;
}

function failure(answer: Answer): TensorAIError | undefined {
  if (answer.error) return fromError(answer.error);
  if (answer.status === "failed") return new TensorAIError("The answer failed.", { code: "server_error" });
}

/** Whether an event ends the answer. */
function last(event: ResponseEvent | { type: "error" }): boolean | TensorAIError {
  if (event.type === "error") return fromError(event);
  if ("response" in event) withText(event.response);
  if (event.type === "response.failed") return failure(event.response) ?? true;
  return event.type === "response.completed" || event.type === "response.incomplete";
}

function decode(text: string, shape: string): unknown {
  let data: unknown;
  let problem = "it isn't JSON";
  try {
    data = JSON.parse(text);
    problem = check(data, shape);
  } catch {}
  if (problem) throw new TensorAIError(`The answer doesn't follow the OpenAI API specification: ${problem}.`, { code: "invalid_response" });
  return data;
}

function fromError(error: unknown, status?: number): TensorAIError {
  const { message, code, param } = (typeof error === "object" && error ? error : { message: error }) as Fields;
  const text = (value: unknown) => (value == null ? undefined : String(value));
  return new TensorAIError(text(message) || "The request failed.", { code: text(code), status, param: text(param) });
}

function fromStatus(status: number, body: string): TensorAIError {
  try {
    const { error } = JSON.parse(body) as Fields;
    if (error) return fromError(error, status);
  } catch {}
  return new TensorAIError(body.slice(0, 300).trim() || "The request failed.", { status });
}

const tooLate = (cause: unknown) => new TensorAIError("The server took too long.", { code: "timeout", cause });

function fromConnection(error: unknown): TensorAIError {
  // fetch only says "fetch failed", and puts the reason in the cause.
  const cause = ((error as Error).cause ?? error) as Error & { code?: string };
  if (cause.code === "UND_ERR_HEADERS_TIMEOUT" || cause.code === "UND_ERR_BODY_TIMEOUT") return tooLate(error);
  return new TensorAIError(`The connection failed: ${cause.message || cause.code || cause}`, { code: "connection_failed", cause: error });
}

/** Turns the lines of a stream into events. `last` says whether an event ends the answer. */
async function* read<T>(response: Response, shape: string, signal: AbortSignal | undefined, last: (event: T) => boolean | TensorAIError): Stream<T> {
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  let data: string[] = [];
  try {
    for (;;) {
      let part;
      try {
        part = await reader.read();
      } catch (error) {
        if (signal?.aborted) throw signal.reason;
        throw fromConnection(error);
      }
      if (part.done) throw new TensorAIError("The stream ended before the answer was complete.", { code: "stream_ended" });
      const lines = (rest + part.value).split("\n");
      rest = lines.pop()!;
      for (const raw of lines) {
        const line = raw.replace(/\r$/, "");
        if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        if (line || !data.length) continue;
        const text = data.join("\n");
        data = [];
        if (text === "[DONE]") return;
        const failed = nested(text);
        if (failed) throw failed;
        const event = decode(text, shape) as T;
        const end = last(event);
        if (end instanceof TensorAIError && (event as Fields).type === "error") throw end;
        yield event;
        if (end instanceof TensorAIError) throw end;
        if (end) return;
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

/** The error in `{"error": …}`, which a server may send in place of an event. */
function nested(text: string): TensorAIError | undefined {
  try {
    const { error } = JSON.parse(text) as Fields;
    if (error) return fromError(error);
  } catch {}
}
