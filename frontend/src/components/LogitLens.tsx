import { useState } from "react";
import { api, LensResult } from "../api";

// Grid: rows = layers (top = final layer), cols = token positions.
// Each cell shows the layer's top next-token guess at that position;
// opacity encodes its probability. Hover for the full top-5.

export default function LogitLens() {
  const [text, setText] = useState("The Eiffel Tower is in the city of");
  const [result, setResult] = useState<LensResult | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true);
    setError("");
    try {
      setResult(await api.logitLens(text));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section>
      <p className="hint">
        Each layer's residual stream, decoded as if it were the final layer.
        Watch the prediction sharpen with depth.
      </p>
      <div className="controls">
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="prompt" />
        <button onClick={run} disabled={busy}>
          {busy ? "running..." : "run"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
      {result && (
        <div className="heatmap-scroll">
          <table className="lens">
            <thead>
              <tr>
                <th>layer</th>
                {result.tokens.map((t, i) => (
                  <th key={i} className="heatmap-col-label">
                    {t}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[...result.layers].reverse().map((layer) => (
                <tr key={layer.layer}>
                  <th className="heatmap-row-label">L{layer.layer}</th>
                  {layer.positions.map((pos, i) => (
                    <td
                      key={i}
                      className="lens-cell"
                      style={{ opacity: 0.25 + 0.75 * pos.top_probs[0] }}
                      title={pos.top_tokens
                        .map((t, j) => `${JSON.stringify(t)} ${pos.top_probs[j]}`)
                        .join("\n")}
                    >
                      {pos.top_tokens[0]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
