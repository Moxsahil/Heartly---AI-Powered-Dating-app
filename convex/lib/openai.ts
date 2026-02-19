import OpenAI from "openai";

// Lazily initialize the OpenAI client to avoid top-level execution during Convex module analysis
let _openai: OpenAI | null = null;
function getOpenAI(): OpenAI {
  if (!_openai) {
    _openai = new OpenAI({
      apiKey: process.env.OPENAI_API_KEY,
    });
  }
  return _openai;
}

// Default models
const EMBEDDING_MODEL = "text-embedding-3-small";
const CHAT_MODEL = "gpt-4o-mini";

/**
 * Generate an embedding vector for the given text
 * Uses the text-embedding-3-small model (1536 dimensions)
 */
export async function generateEmbedding(text: string): Promise<number[]> {
  const response = await getOpenAI().embeddings.create({
    model: EMBEDDING_MODEL,
    input: text,
  });

  return response.data[0].embedding;
}

/**
 * Generate a chat completion for the given prompt
 * Uses gpt-4o-mini model by default
 */
export async function generateChatCompletion(
  prompt: string,
  options?: {
    maxTokens?: number;
    temperature?: number;
  },
): Promise<string> {
  const response = await getOpenAI().chat.completions.create({
    model: CHAT_MODEL,
    messages: [{ role: "user", content: prompt }],
    max_tokens: options?.maxTokens ?? 150,
    temperature: options?.temperature ?? 0.7,
  });

  return response.choices[0].message.content ?? "";
}
