# TensorAI Node

The TypeScript and JavaScript library for the [TensorAI](https://tensorai.co) API: open models, paid by the token.

> **Coming soon.** The TensorAI API isn't open yet and this library isn't released, so the steps below don't work yet.

```bash
npm install tensorai
```

Set your key, which the library finds by itself:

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
const events = await client.responses.create({ model: "qwen3.5-9b", input: "Tell me a story.", stream: true });
for await (const event of events) {
  if (event.type === "response.output_text.delta") process.stdout.write(event.delta);
}
```

Types and errors, such as `RateLimitError`, are in the same package. It needs Node 22.12 or newer.

## What works

- **Responses**, with streaming, thinking, function calling, JSON and web search
- **Chat completions**, with streaming, thinking, function calling and JSON
- **The model list**

Anything else in the OpenAI format, such as images or embeddings, gives a "not found" error.

The [docs](https://tensorai.co/docs) cover each of these.

## Settings

| Variable | What it does |
|---|---|
| `TENSORAI_API_KEY` | Your key |
| `TENSORAI_BASE_URL` | Another address, for testing |

If you use OpenAI too, your key and settings in `OPENAI_` variables aren't used, and are never sent to TensorAI.

## About the OpenAI format

This is TensorAI's own library. It isn't a fork of OpenAI's, and OpenAI doesn't make or endorse it. The TensorAI API uses the OpenAI format, which many companies share, and this library sends its requests with the open-source [`openai`](https://www.npmjs.com/package/openai) package.

## Test

The tests talk to [tensorai-test-server](https://github.com/tensorai-co/tensorai-test-server), so they don't use a real key. Start it with `go run .` in its folder, then:

```bash
npm test
```

## License

Apache 2.0
