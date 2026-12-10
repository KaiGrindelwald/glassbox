import { useState } from "react";
import { api, PatchResult } from "../api";

// Activation patching: copy residual-stream activations from the source run
// into the target run over [layer_start..layer_end] x [pos_start..pos_end),
// and see how far the next-token prediction moves.

export default function PatchingView() {
  const [source, setSource] = useState("The capital of Italy is");
  const [target, setTarget] = useState("The capital of France is");
  const [layerStart, setLayerStart] = useState(0);
  const [layerEnd, setLayerEnd] = useState(11);
  const [posStart, setPosStart] = useState(0);
  const [posEnd, setPosEnd] = useState(5);
  const [result, setResult] = useState<PatchResult | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    setError("");
    try {
      setResult(await api.patch(source, target, layerStart, layerEnd, posStart, posEnd));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const num = (v: number, set: (n: number) => void) => (
    <input type="number" value={v} min={0} onChange={(e) => set(Number(e.target.value))} />
  );

  return (
    <section>
      <p className="hint">
        Prompts must tokenize to the same length (aligned patching). The KL
        number is how much the patch causally moved the output distribution.
      </p>
      <div className="controls column">
        <label>
          source <input value={source} onChange={(e) => setSource(e.target.value)} />
        </label>
        <label>
          target <input value={target} onChange={(e) => setTarget(e.target.value)} />
        </label>
        <div className="controls">
          <label>layers {num(layerStart, setLayerStart)} to {num(layerEnd, setLayerEnd)}</label>
          <label>positions {num(posStart, setPosStart)} to {num(posEnd, setPosEnd)}</label>
          <button onClick={run} disabled={busy}>
            {busy ? "running..." : "patch"}
          </button>
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      {result && (
        <div className="patch-results">
          <div>
            <h3>clean target prediction</h3>
            <ol>
              {result.clean_top.map((t, i) => (
                <li key={i}>
                  <code>{JSON.stringify(t.token)}</code> {t.prob}
                </li>
              ))}
            </ol>
          </div>
          <div>
            <h3>after patching</h3>
            <ol>
              {result.patched_top.map((t, i) => (
                <li key={i}>
                  <code>{JSON.stringify(t.token)}</code> {t.prob}
                </li>
              ))}
            </ol>
          </div>
          <p className="kl">
            KL(patched ‖ clean) = <strong>{result.kl_patched_vs_clean}</strong>
          </p>
        </div>
      )}
    </section>
  );
}
