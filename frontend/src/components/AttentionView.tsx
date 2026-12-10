import { useState } from "react";
import { api, AttentionResult } from "../api";
import Heatmap from "./Heatmap";

export default function AttentionView() {
  const [text, setText] = useState("When Mary and John went to the store, John gave a drink to");
  const [layer, setLayer] = useState(5);
  const [head, setHead] = useState(0);
  const [result, setResult] = useState<AttentionResult | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    setError("");
    try {
      setResult(await api.attention(text, layer));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section>
      <p className="hint">
        Attention probabilities: row = query token, column = key token. Try the
        IOI prompt and look for name-mover heads in the later layers.
      </p>
      <div className="controls">
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="prompt" />
        <label>
          layer
          <input
            type="number"
            min={0}
            max={result ? result.n_layers - 1 : 11}
            value={layer}
            onChange={(e) => setLayer(Number(e.target.value))}
          />
        </label>
        <button onClick={run} disabled={busy}>
          {busy ? "running..." : "run"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
      {result && (
        <>
          <div className="controls">
            <label>
              head
              <input
                type="number"
                min={0}
                max={result.n_heads - 1}
                value={head}
                onChange={(e) => setHead(Math.max(0, Math.min(result.n_heads - 1, Number(e.target.value))))}
              />
            </label>
            <span className="hint">
              layer {result.layer}, {result.n_heads} heads
            </span>
          </div>
          <Heatmap
            values={result.heads[head]}
            rowLabels={result.tokens}
            colLabels={result.tokens}
            cellTitle={(r, c, v) =>
              `${JSON.stringify(result.tokens[r])} attends to ${JSON.stringify(result.tokens[c])}: ${v.toFixed(3)}`
            }
          />
        </>
      )}
    </section>
  );
}
