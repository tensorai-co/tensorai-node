// These tests talk to ../tensorai-test-server, which must be running.
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import TensorAI, { AuthenticationError, TensorAIError, type Responses } from "../src/index.ts";

const server = process.env.TEST_SERVER ?? "http://127.0.0.1:8787";
const answer = "Hello from TensorAI";
const model = "qwen3.5-9b";
const city = {
  type: "object",
  properties: { city: { type: "string" }, population: { type: "integer" } },
  required: ["city", "population"],
  additionalProperties: false,
};

beforeEach(() => {
  Object.assign(process.env, {
    TENSORAI_API_KEY: "test-key",
    TENSORAI_BASE_URL: `${server}/v1`,
    // Someone who also uses OpenAI has these set. The test server refuses a request that carries any of them.
    OPENAI_API_KEY: "key-theirs",
    OPENAI_ADMIN_KEY: "admin-theirs",
    OPENAI_ORG_ID: "org-theirs",
    OPENAI_PROJECT_ID: "project-theirs",
    OPENAI_WEBHOOK_SECRET: "secret-theirs",
    OPENAI_CUSTOM_HEADERS: "X-Secret: header-theirs\nAuthorization: Bearer header-theirs",
    OPENAI_BASE_URL: "http://127.0.0.1:1/theirs",
  });
});

const last = async () => (await fetch(`${server}/_last`)).json() as Promise<{ path: string; headers: Record<string, string> }>;

test("answer", async () => {
  const response: Responses.Response = await new TensorAI().responses.create({ model, input: "Hello" });
  assert.equal(response.output_text, answer);
});

test("sends only our settings", async () => {
  await new TensorAI().responses.create({ model, input: "Hello" });
  const { path, headers } = await last();
  assert.equal(path, "/v1/responses");
  assert.equal(headers.authorization, "Bearer test-key");
  assert.match(headers["user-agent"]!, /^TensorAI\/JS/);
});

test("options stay ours", async () => {
  const client = new TensorAI({ defaultHeaders: { "X-Mine": "yes" } }).withOptions({ maxRetries: 5 });
  await client.responses.create({ model, input: "Hello" });
  assert.equal(client.maxRetries, 5);
  assert.equal((await last()).headers["x-mine"], "yes");
});

test("stream", async () => {
  let text = "";
  for await (const event of await new TensorAI().responses.create({ model, input: "Hello", stream: true })) {
    if (event.type === "response.output_text.delta") text += event.delta;
  }
  assert.equal(text, answer);
});

test("thinking", async () => {
  const { output } = await new TensorAI().responses.create({ model, input: "Hello", reasoning: { effort: "high" } });
  assert.deepEqual(output.map((item) => item.type), ["reasoning", "message"]);
});

test("function call", async () => {
  const tools = [{ type: "function" as const, name: "get_weather", strict: true, parameters: city }];
  const [call] = (await new TensorAI().responses.create({ model, input: "Weather?", tools })).output;
  assert(call?.type === "function_call");
  assert.equal(call.name, "get_weather");
  assert.deepEqual(JSON.parse(call.arguments), { city: "Paris" });
});

test("JSON", async () => {
  const text = { format: { type: "json_schema" as const, name: "city", strict: true, schema: city } };
  const response = await new TensorAI().responses.create({ model, input: "Paris", text });
  assert.deepEqual(JSON.parse(response.output_text), { city: "Paris", population: 2100000 });
});

test("web search", async () => {
  const [search, message] = (await new TensorAI().responses.create({ model, input: "News?", tools: [{ type: "web_search" }] })).output;
  assert.equal(search?.type, "web_search_call");
  assert(message?.type === "message" && message.content[0]?.type === "output_text");
  const [source] = message.content[0].annotations;
  assert(source?.type === "url_citation");
  assert.equal(source.url, "https://nasa.gov/news");
});

test("chat", async () => {
  const client = new TensorAI();
  const messages = [{ role: "user" as const, content: "Hello" }];
  assert.equal((await client.chat.completions.create({ model, messages })).choices[0]?.message.content, answer);
  let text = "";
  for await (const chunk of await client.chat.completions.create({ model, messages, stream: true })) {
    text += chunk.choices[0]?.delta.content ?? "";
  }
  assert.equal(text, answer);
});

test("models", async () => {
  const ids = (await new TensorAI().models.list()).data.map((m) => m.id);
  assert(ids.includes(model));
});

test("retries", async () => {
  assert.equal((await new TensorAI().responses.create({ model, input: "busy" })).output_text, answer);
});

test("errors", async () => {
  await assert.rejects(new TensorAI({ apiKey: "wrong" }).responses.create({ model, input: "Hello" }), (error) => {
    assert(error instanceof AuthenticationError);
    return error.code === "invalid_api_key";
  });
  delete process.env.TENSORAI_API_KEY;
  assert.throws(() => new TensorAI(), (error) => error instanceof TensorAIError && /TENSORAI_API_KEY/.test(error.message));
});
