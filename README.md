# TensorAI Node

The TypeScript and JavaScript library for the [TensorAI](https://tensorai.co) API. It also works with your own server, or an engine on your computer.

> **Coming soon.** The TensorAI API isn't open yet, and this library isn't on npm yet. Until then, you can use a copy of this repo with any other server.

```bash
npm install tensorai
```

Get a key from your TensorAI dashboard, then set it:

```bash
export TENSORAI_API_KEY="your-key"
```

## Ask a question

```typescript
import TensorAI from "tensorai";

const client = new TensorAI();

const response = await client.responses.create({ model: "qwen3.5-9b", input: "Write a haiku about the sea." });
console.log(response.output_text);
```

## Stream the answer

```typescript
for await (const event of await client.responses.create({ model: "qwen3.5-9b", input: "Tell me a story.", stream: true })) {
  if (event.type === "response.output_text.delta") process.stdout.write(event.delta);
}
```

## Use any server

The API follows the OpenAI API specification, and so do engines such as [vLLM](https://docs.vllm.ai) and [llama.cpp](https://github.com/ggml-org/llama.cpp). Give the client an address, with any domain and port:

```typescript
const client = new TensorAI({ baseURL: "http://localhost:8000/v1" });
```

Or set `TENSORAI_BASE_URL`. A local engine needs no key. If you've set one, it's sent to that address, so only use servers you trust.

## What works

- **Responses**, with streaming, thinking, function calling, JSON and web search
- **Chat completions**, with streaming, thinking, function calling and JSON
- **The model list**

Failed requests give `TensorAIError`, with a `status` and a `code`. An answer that breaks the specification is an error too, so you never get half of one. You can also change `timeout`, `maxRetries` and `headers`, and send options that only your server has with `extra_body`. The [docs](https://tensorai.co/docs) cover the rest.

It needs Node.js 22.12 or newer. It uses no other packages. It's TensorAI's own library, not a fork of OpenAI's, and it never reads your `OPENAI_` settings.

## Test

```bash
npm install
npm test
```

To test against a real model, start one with vLLM. This needs Linux and an NVIDIA GPU:

```bash
pip install vllm
vllm serve Qwen/Qwen3.5-2B --max-model-len 8192 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

On other computers, use llama.cpp:

```bash
llama-server -hf unsloth/Qwen3.5-2B-GGUF --port 8000 --jinja --ctx-size 32768 --reasoning-budget 400
```

Then, in another terminal:

```bash
TENSORAI_BASE_URL=http://localhost:8000/v1 node --test test/e2e.test.ts
```

The tests need Node.js 22.18 or newer.

## License

MIT
