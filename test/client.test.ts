import assert from "node:assert/strict";
import { createServer, type IncomingHttpHeaders } from "node:http";
import type { AddressInfo } from "node:net";
import { after, beforeEach, test } from "node:test";
import TensorAI, { TensorAIError, VERSION } from "../src/index.ts";

const usage = { input_tokens: 5, input_tokens_details: { cached_tokens: 0 }, output_tokens: 7, output_tokens_details: { reasoning_tokens: 3 }, total_tokens: 12 };
const text = { type: "output_text", text: "Hello 🌊", annotations: [], logprobs: [] };
const message = { id: "msg_1", type: "message", status: "completed", role: "assistant", content: [text] };
const chat = { id: "chat_1", created: 1, model: "m" };
const failed = { id: "r", object: "response", created_at: 1, status: "failed", model: "m", output: [], error: { code: "server_error", message: "Broke." } };
const question = { model: "m", input: "Hello" };

const response = (output: object[], changes = {}) =>
  JSON.stringify({ id: "resp_1", object: "response", created_at: 1, status: "completed", model: "m", error: null, incomplete_details: null, output, usage, ...changes });
const event = (type: string, fields = {}) => `data: ${JSON.stringify({ type, sequence_number: 1, ...fields })}\n\n`;
const delta = (text: string) => event("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta: text });

// Answers each request with the next reply (the last one repeats) and records what was sent.
type Reply = string | [status: number, body: string];
let replies: Reply[] = [];
let sent: { method: string; path: string; headers: IncomingHttpHeaders; body: any }[] = [];
let silent = false;
const server = createServer(async (request, answer) => {
  let body = "";
  for await (const part of request) body += part;
  const reply = replies[Math.min(sent.length, replies.length - 1)]!;
  sent.push({ method: request.method!, path: request.url!, headers: request.headers, body: body && JSON.parse(body) });
  if (silent) return;
  const [status, content] = typeof reply === "string" ? [200, reply] : reply;
  answer.writeHead(status, { "Retry-After": "0" });
  for (const byte of Buffer.from(content)) answer.write(Buffer.of(byte)); // One byte at a time, as a slow network might.
  answer.end();
});
await new Promise<void>((ready) => server.listen(0, "127.0.0.1", ready));
const address = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
after(() => {
  server.closeAllConnections();
  server.close();
});

beforeEach(() => {
  silent = false;
  // Someone who also uses OpenAI has these set. None may ever be sent.
  for (const name of ["API_KEY", "ORG_ID", "PROJECT_ID", "CUSTOM_HEADERS"]) process.env[`OPENAI_${name}`] = "X-Secret: theirs";
  process.env.OPENAI_BASE_URL = "http://127.0.0.1:1/theirs";
  process.env.TENSORAI_API_KEY = "test-key";
  process.env.TENSORAI_BASE_URL = address;
});

function reply(...list: Reply[]) {
  replies = list;
  sent = [];
}

const fails = (fields: Partial<TensorAIError>, words = /./) => (error: unknown) => {
  assert(error instanceof TensorAIError);
  assert.match(error.message, words);
  for (const [name, value] of Object.entries(fields)) assert.equal(error[name as keyof TensorAIError], value);
  return true;
};

test("answer", async () => {
  reply(response([{ id: "rs_1", type: "reasoning", summary: [], content: [{ type: "reasoning_text", text: "Hmm" }] }, message]));
  const answer = await new TensorAI().responses.create({ ...question, reasoning: { effort: "high" }, extra_body: { top_k: 5 } });
  assert.equal(answer.output_text, "Hello 🌊");
  assert.equal(answer.output[0]?.type === "reasoning" && answer.output[0].content?.[0]?.text, "Hmm");
  assert.equal(answer.usage?.output_tokens_details?.reasoning_tokens, 3);

  const { method, path, headers, body } = sent[0]!;
  assert.equal(`${method} ${path}`, "POST /v1/responses");
  assert.equal(headers.authorization, "Bearer test-key");
  assert.equal(headers["user-agent"], `tensorai-node/${VERSION}`);
  assert.deepEqual(body, { ...question, reasoning: { effort: "high" }, top_k: 5 });
  assert(!Object.entries(headers).some(([name, value]) => name.startsWith("openai") || String(value).includes("theirs")));
});

test("stream", async () => {
  const odd = event("response.new_kind", { delta: { a: 1 } });
  reply(`: keep-alive\n\nevent: x\r\n${delta("Hello ")}${delta("🌊")}${odd}${event("response.completed", { response: JSON.parse(response([message])) })}`);
  let written = "";
  let whole = "";
  for await (const event of await new TensorAI().responses.create({ ...question, stream: true })) {
    if (event.type === "response.output_text.delta") written += event.delta;
    if (event.type === "response.completed") whole = event.response.output_text;
  }
  assert.equal(written, "Hello 🌊");
  assert.equal(whole, written);
  assert.equal(sent[0]!.body.stream, true);
});

test("local engines", async () => {
  // vLLM and llama.cpp leave these details out.
  const usage = { input_tokens: 5, input_tokens_details: {}, output_tokens: 7, total_tokens: 12 };
  const end = JSON.parse(response([{ ...message, content: [{ ...text, logprobs: null }] }], { usage }));
  const start = { id: "r", object: "response", status: "in_progress" };
  reply([["created", start], ["completed", end]].map(([name, response]) => `data: ${JSON.stringify({ type: `response.${name}`, response })}\n\n`).join(""));
  const texts = [];
  for await (const event of await new TensorAI().responses.create({ ...question, stream: true })) {
    if ("response" in event) texts.push(event.response.output_text);
  }
  assert.deepEqual(texts, ["", "Hello 🌊"]);
});

test("function call", async () => {
  const call = { id: "fc_1", type: "function_call", status: "completed", call_id: "call_1", name: "get_weather", arguments: '{"city":"Paris"}', their_own: 1 };
  reply(response([call]), response([message]));
  const client = new TensorAI();
  const ask = { role: "user" as const, content: "Weather?" };
  const { output } = await client.responses.create({ model: "m", input: [ask], tools: [{ type: "function", name: "get_weather", parameters: {}, strict: true }] });
  assert(output[0]?.type === "function_call");
  assert.deepEqual(JSON.parse(output[0].arguments), { city: "Paris" });
  const result = { type: "function_call_output" as const, call_id: "call_1", output: "Sunny" };
  await client.responses.create({ model: "m", input: [ask, ...output, result] });
  assert.deepEqual(sent[1]!.body.input, [ask, call, result]);
});

test("web search", async () => {
  const source = { type: "url_citation", start_index: 0, end_index: 4, url: "https://nasa.gov", title: "NASA" };
  const search = { id: "ws_1", type: "web_search_call", status: "completed", action: { type: "search" } };
  reply(response([search, { type: "a_new_kind", status: 7 }, { ...message, content: [{ ...text, annotations: [source] }] }]));
  const { output } = await new TensorAI().responses.create({ ...question, tools: [{ type: "web_search" }] });
  const last = output[2];
  assert(last?.type === "message" && last.content[0]?.type === "output_text");
  assert.equal(last.content[0].annotations[0]?.url, "https://nasa.gov");
});

test("chat", async () => {
  const call = { id: "call_1", type: "function", function: { name: "f", arguments: "{}" } };
  const chunk = (content: string) => `data: ${JSON.stringify({ object: "chat.completion.chunk", ...chat, choices: [{ index: 0, delta: { content }, finish_reason: null }] })}\n\n`;
  reply(
    JSON.stringify({ object: "chat.completion", ...chat, choices: [{ index: 0, message: { role: "assistant", content: null, tool_calls: [call] }, logprobs: null, finish_reason: "tool_calls" }] }),
    `${chunk("Hello")}${chunk(" 🌊")}data: [DONE]\n\n`,
  );
  const { completions } = new TensorAI().chat;
  const ask = { model: "m", messages: [{ role: "user" as const, content: "Hello" }] };
  assert.equal((await completions.create(ask)).choices[0]?.message.tool_calls?.[0]?.function.name, "f");
  assert.equal(sent[0]!.path, "/v1/chat/completions");
  let written = "";
  for await (const { choices } of await completions.create({ ...ask, stream: true })) written += choices[0]?.delta.content ?? "";
  assert.equal(written, "Hello 🌊");
});

test("models", async () => {
  const model = { id: "a/b", object: "model", created: 1, owned_by: "us" };
  reply(JSON.stringify({ object: "list", data: [model] }), JSON.stringify(model));
  const { models } = new TensorAI();
  assert.deepEqual(await models.list(), [model]);
  assert.equal((await models.get("a/b")).owned_by, "us");
  assert.equal(sent[1]!.path, "/v1/models/a%2Fb");
});

test("retries", async () => {
  const busy: Reply = [429, '{"error":{"message":"Slow down.","type":"x","code":"rate_limit_exceeded","param":null}}'];
  reply(busy, [503, "oops"], response([message]));
  assert.equal((await new TensorAI().responses.create(question)).output_text, "Hello 🌊");
  assert.equal(sent.length, 3);
  reply(busy);
  await assert.rejects(new TensorAI().responses.create(question), fails({ status: 429, code: "rate_limit_exceeded" }, /Slow down/));
  assert.equal(sent.length, 3);
});

test("errors", async () => {
  reply([400, '{"error":{"message":"Bad.","type":"x","code":"invalid_value","param":"input"}}']);
  await assert.rejects(new TensorAI().responses.create({ ...question, stream: true }), fails({ status: 400, code: "invalid_value", param: "input" }));
  assert.equal(sent.length, 1);
  reply([404, "page not found"]);
  await assert.rejects(new TensorAI().responses.create(question), fails({ status: 404 }, /page not found/));
  const nowhere = new TensorAI({ baseURL: "http://127.0.0.1:1", maxRetries: 0 });
  await assert.rejects(nowhere.models.list(), fails({ code: "connection_failed" }));
  silent = true;
  await assert.rejects(new TensorAI({ timeout: 30 }).models.list(), fails({ code: "timeout" }));
  await assert.rejects(new TensorAI().models.list({ signal: AbortSignal.timeout(30) }), { name: "TimeoutError" });
});

// Whatever breaks the spec is an error, and never an empty answer.
for (const [body, problem] of [
  ["<html>", "it isn't JSON"],
  ["[]", "the answer should be an object"],
  [response([{ ...message, content: [{ ...text, text: undefined }] }]), "output[0].content[0].text is missing"],
  [response([{ ...message, content: [{ ...text, text: 7 }] }]), "output[0].content[0].text should be text"],
  [response([], { usage: { ...usage, total_tokens: "12" } }), "usage.total_tokens should be a number"],
  [response([], { output: undefined }), "output is missing"],
] as const) {
  test(`broken answer: ${problem}`, async () => {
    reply(body);
    await assert.rejects(new TensorAI().responses.create(question), (error: TensorAIError) => error.code === "invalid_response" && error.message.includes(problem));
  });
}

test("failed answer", async () => {
  reply(JSON.stringify(failed));
  await assert.rejects(new TensorAI().responses.create(question), fails({ code: "server_error" }, /Broke/));
});

for (const [end, code] of [
  ["", "stream_ended"],
  [event("response.failed", { response: failed }), "server_error"],
  [event("error", { code: "x", message: "Broke.", param: null }), "x"],
  ['data: {"error":{"message":"Broke.","code":"y"}}\n\n', "y"],
  [event("response.output_text.delta"), "invalid_response"],
] as const) {
  test(`broken stream: ${code}`, async () => {
    reply(delta("Hel") + end);
    let written = "";
    const run = async () => {
      for await (const event of await new TensorAI().responses.create({ ...question, stream: true })) {
        if (event.type === "response.output_text.delta") written += event.delta;
      }
    };
    await assert.rejects(run(), fails({ code }));
    assert.equal(written, "Hel");
  });
}

test("address", async () => {
  delete process.env.TENSORAI_API_KEY;
  for (const [path, want] of [["", "/v1/models"], ["/", "/v1/models"], ["/v1/", "/v1/models"], ["/my/api", "/my/api/models"]]) {
    process.env.TENSORAI_BASE_URL = address + path;
    reply('{"object":"list","data":[]}');
    await new TensorAI().models.list();
    assert.equal(sent[0]!.path, want);
    assert.equal(sent[0]!.headers.authorization, undefined); // A local engine needs no key.
  }
  assert.throws(() => new TensorAI({ baseURL: "localhost:8000" }), fails({ code: "invalid_base_url" }));
  delete process.env.TENSORAI_BASE_URL;
  assert.throws(() => new TensorAI(), fails({ code: "no_api_key" }, /TENSORAI_API_KEY/));
});
