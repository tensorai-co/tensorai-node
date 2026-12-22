// These talk to a real server, such as vLLM. The README shows how to start one:
//
//   TENSORAI_BASE_URL=http://localhost:8000/v1 node --test test/e2e.test.ts
import assert from "node:assert/strict";
import { before, describe, test } from "node:test";
import TensorAI, { TensorAIError } from "../src/index.ts";

const city = { type: "object", properties: { city: { type: "string" } }, required: ["city"], additionalProperties: false };

describe("end to end", { skip: !process.env.TENSORAI_BASE_URL && "set TENSORAI_BASE_URL to run these" }, () => {
  let client: TensorAI;
  let model: string;
  before(async () => {
    client = new TensorAI();
    model = (await client.models.list())[0]!.id;
  });

  test("answer", async () => {
    const response = await client.responses.create({ model, input: "Say hello." });
    assert(response.output_text && response.usage?.output_tokens);
  });

  test("stream", async () => {
    let text = "";
    let whole = "";
    for await (const event of await client.responses.create({ model, input: "Count to five.", stream: true })) {
      if (event.type === "response.output_text.delta") text += event.delta;
      if (event.type === "response.completed") whole = event.response.output_text;
    }
    assert(text);
    assert.equal(text, whole);
  });

  test("thinking", async () => {
    // Qwen3.5's small models only think when asked to, with an option that isn't in the OpenAI spec.
    const extra_body = { chat_template_kwargs: { enable_thinking: true } };
    const response = await client.responses.create({ model, input: "What is 17 + 25?", extra_body });
    const [thought] = response.output;
    assert(thought?.type === "reasoning" && thought.content?.[0]?.text);
    assert(response.output_text);
  });

  test("function call", async () => {
    const tools = [{ type: "function" as const, name: "get_weather", description: "Gets the weather in a city.", parameters: city, strict: true }];
    const question = { role: "user" as const, content: "What's the weather in Paris? Use the tool." };
    const { output } = await client.responses.create({ model, input: [question], tools });
    const call = output.find((item) => item.type === "function_call");
    assert(call?.name === "get_weather" && JSON.parse(call.arguments).city);
    const result = { type: "function_call_output" as const, call_id: call.call_id, output: "Sunny, 21 degrees" };
    assert((await client.responses.create({ model, input: [question, ...output, result], tools })).output_text);
  });

  test("JSON", async () => {
    const text = { format: { type: "json_schema" as const, name: "city", schema: city, strict: true } };
    const response = await client.responses.create({ model, input: "What is the capital of France?", text });
    assert(JSON.parse(response.output_text).city);
  });

  test("chat", async () => {
    const question = { model, messages: [{ role: "user" as const, content: "Say hello." }] };
    assert((await client.chat.completions.create(question)).choices[0]?.message.content);
    let text = "";
    for await (const { choices } of await client.chat.completions.create({ ...question, stream: true })) text += choices[0]?.delta.content ?? "";
    assert(text);
  });

  test("unknown model", async () => {
    await assert.rejects(client.models.get("no-such-model"), (error) => error instanceof TensorAIError && error.status === 404);
  });
});
