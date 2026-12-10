// Typed client for the glassbox API.

export interface Info {
  model: string;
  n_layers: number;
  n_heads: number;
}

export interface LensPosition {
  top_tokens: string[];
  top_probs: number[];
}

export interface LensResult {
  tokens: string[];
  layers: { layer: number; positions: LensPosition[] }[];
}

export interface AttentionResult {
  tokens: string[];
  layer: number;
  n_layers: number;
  n_heads: number;
  heads: number[][][];
}

export interface TokenProb {
  token: string;
  prob: number;
}

export interface PatchResult {
  source_tokens: string[];
  target_tokens: string[];
  clean_top: TokenProb[];
  patched_top: TokenProb[];
  kl_patched_vs_clean: number;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(detail.detail ?? res.statusText);
  }
  return res.json();
}

export const api = {
  info: (): Promise<Info> => fetch("/api/info").then((r) => r.json()),
  logitLens: (text: string): Promise<LensResult> => post("/api/logit_lens", { text }),
  attention: (text: string, layer: number): Promise<AttentionResult> =>
    post("/api/attention", { text, layer }),
  patch: (
    source_text: string,
    target_text: string,
    layer_start: number,
    layer_end: number,
    pos_start: number,
    pos_end: number
  ): Promise<PatchResult> =>
    post("/api/patch", { source_text, target_text, layer_start, layer_end, pos_start, pos_end }),
};
