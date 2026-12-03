/**
 * ASR model configuration and display utilities.
 * Shared between App.tsx and SettingsPanel.tsx.
 */

// Models served by the in-process Rust engines:
//  - Whisper family → whisper.cpp (Metal), the non-gated default
//  - Cohere Transcribe → full-Rust MLX engine (gated, opt-in)
// Whisper is the default. (Qwen3-ASR is not yet implemented in Rust and is
// intentionally omitted to avoid a non-functional, sidecar-only option.)
export const MODEL_SIZES: Record<string, string> = {
  // Whisper models
  "mlx-community/whisper-large-v3-turbo": "Turbo",
  "mlx-community/whisper-large-v3": "1.5B",
  "mlx-community/whisper-medium": "769M",
  "mlx-community/whisper-small": "244M",
  "mlx-community/whisper-base": "74M",
  "mlx-community/whisper-tiny": "39M",
  // Parakeet TDT (NVIDIA, Japanese-specialized; non-gated)
  "mlx-community/parakeet-tdt_ctc-0.6b-ja": "0.6B",
  // Haas-ja (Third Intelligence; Parakeet-TDT with a KDA prediction network;
  // unofficial MLX conversion, non-gated)
  "mrjnzzz/Haas-ja-v1.0-mlx": "0.6B",
  // DeNA's fine-tunes of the two above on conversational speech (official
  // .nemo checkpoints, converted for MLX on first load; non-gated)
  "dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue": "0.6B",
  "dena-ai/Haas-ja-v1.0-dialogue": "0.6B",
  // Cohere Transcribe (gated; BF16 ~4GB)
  "CohereLabs/cohere-transcribe-03-2026": "2B",
};

export const MODEL_ORDER = [
  "mlx-community/whisper-large-v3-turbo",
  "mlx-community/whisper-large-v3",
  "mlx-community/whisper-medium",
  "mlx-community/whisper-small",
  "mlx-community/whisper-base",
  "mlx-community/whisper-tiny",
  "mlx-community/parakeet-tdt_ctc-0.6b-ja",
  "mrjnzzz/Haas-ja-v1.0-mlx",
  "dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue",
  "dena-ai/Haas-ja-v1.0-dialogue",
  "CohereLabs/cohere-transcribe-03-2026",
];

/// The default model used when no valid selection is stored.
export const DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo";

/// Models that require user-provided HF authentication and license acceptance.
/// Hidden from the model picker unless the user opts in via Advanced Settings.
export const GATED_MODELS = new Set<string>([
  "CohereLabs/cohere-transcribe-03-2026",
]);

export const isGatedModel = (name: string): boolean => GATED_MODELS.has(name);

export const SUPPORTED_LANGUAGES = [
  { code: "auto", name: "Auto-detect" },
  { code: "ja", name: "Japanese" },
  { code: "en", name: "English" },
  { code: "zh", name: "Chinese" },
  { code: "ko", name: "Korean" },
  { code: "de", name: "German" },
  { code: "fr", name: "French" },
  { code: "es", name: "Spanish" },
];

export const getModelDisplayName = (name: string): string => {
  const parts = name.split("/");
  const modelPart = parts[parts.length - 1];

  if (modelPart.includes("Qwen3-ASR")) {
    return modelPart
      .replace("-8bit", "")
      .replace("Qwen3-ASR-", "Qwen3-ASR ");
  }

  if (modelPart.toLowerCase().includes("cohere-transcribe")) {
    return "Cohere Transcribe 2B";
  }

  const dialogue = isDialogueModel(name);

  if (modelPart.toLowerCase().includes("parakeet")) {
    return dialogue ? "Parakeet TDT (JA, dialogue)" : "Parakeet TDT (JA) 0.6B";
  }

  if (modelPart.toLowerCase().includes("haas-ja")) {
    return dialogue ? "Haas (JA, dialogue)" : "Haas (JA) 0.6B";
  }

  return modelPart
    .replace("whisper-", "Whisper ")
    .split("-")
    .map((s) => s.charAt(0).toUpperCase() + s.slice(1))
    .join(" ");
};

export const getModelSize = (name: string): string => {
  return MODEL_SIZES[name] || "unknown";
};

/// DeNA's fine-tunes for conversational speech (meetings, calls).
const isDialogueModel = (name: string): boolean => name.endsWith("-dialogue");

export const getModelFamily = (name: string): string => {
  if (name.includes("Qwen3-ASR")) return "Qwen3";
  if (name.toLowerCase().includes("cohere-transcribe")) return "Cohere";
  const dialogue = isDialogueModel(name) ? " Dialogue" : "";
  if (name.toLowerCase().includes("parakeet")) return `Parakeet${dialogue}`;
  if (name.toLowerCase().includes("haas-ja")) return `Haas${dialogue}`;
  if (name.includes("whisper")) return "Whisper";
  return "Unknown";
};

export const getModelShortName = (name: string): string => {
  const family = getModelFamily(name);
  const size = getModelSize(name);
  return `${family} · ${size}`;
};

// Post-processing LLMs (download size), in picker order. Gemma 4 E4B is the
// default; the Qwen models stay for installs that already downloaded them.
export const POSTPROCESS_MODEL_SIZES: Record<string, string> = {
  // Minutes / meeting notes only (too slow for dictation).
  "mlx-community/Qwen3.6-27B-4bit": "~16GB",
  "mlx-community/gemma-4-e4b-it-4bit": "~5GB",
  "mlx-community/Qwen3.5-4B-4bit": "~3GB",
  "mlx-community/Qwen3.5-2B-4bit": "~1.7GB",
  "mlx-community/Qwen3-8B-4bit": "~5GB",
  "mlx-community/Qwen3-4B-4bit": "~2.5GB",
  "mlx-community/Qwen3-1.7B-4bit": "~1.3GB",
};

/**
 * "mlx-community/Qwen3.5-4B-4bit" → "Qwen3.5 4B",
 * "mlx-community/gemma-4-e4b-it-4bit" → "Gemma 4 E4B"
 */
export function getPostprocessModelName(modelId: string): string {
  const name = (modelId.split("/").pop() ?? modelId).replace(/-4bit$/, "");
  const gemma = name.match(/^gemma-(\d+)-(\w+?)-it$/);
  if (gemma) return `Gemma ${gemma[1]} ${gemma[2].toUpperCase()}`;
  return name.replace("-", " ");
}
