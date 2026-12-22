import { OpenAI, OpenAIError, type ClientOptions as BaseOptions } from "openai";

export type * from "openai/resources";
export {
  APIConnectionError,
  APIConnectionTimeoutError,
  APIError,
  APIUserAbortError,
  AuthenticationError,
  BadRequestError,
  ConflictError,
  InternalServerError,
  NotFoundError,
  OpenAIError as TensorAIError,
  PermissionDeniedError,
  RateLimitError,
  UnprocessableEntityError,
} from "openai";

export const BASE_URL = "https://api.tensorai.co/v1";

/** `apiKey` defaults to TENSORAI_API_KEY, and `baseURL` to TENSORAI_BASE_URL or our address. */
export type ClientOptions = Omit<BaseOptions, "adminAPIKey" | "organization" | "project" | "webhookSecret">;

const setting = (name: string) => globalThis.process?.env?.[name]?.trim() || undefined;

/** Calls the TensorAI API. */
export class TensorAI extends OpenAI {
  constructor(options: ClientOptions = {}) {
    const apiKey = options.apiKey ?? setting("TENSORAI_API_KEY");
    if (!apiKey) throw new OpenAIError("No API key. Set TENSORAI_API_KEY, or pass apiKey to the client.");
    const { defaultHeaders } = options;
    // `null` stops the parent class from reading these from OPENAI_ settings and sending them to TensorAI.
    super({
      ...options,
      apiKey,
      baseURL: options.baseURL ?? setting("TENSORAI_BASE_URL") ?? BASE_URL,
      adminAPIKey: null,
      organization: null,
      project: null,
      webhookSecret: null,
    });
    // It also adds the headers in OPENAI_CUSTOM_HEADERS, so put back only the ones we were given.
    this._options.defaultHeaders = defaultHeaders;
  }
}

export default TensorAI;
