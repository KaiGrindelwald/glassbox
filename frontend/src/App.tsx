import { useEffect, useState } from "react";
import { api, Info } from "./api";
import AttentionView from "./components/AttentionView";
import LogitLens from "./components/LogitLens";
import PatchingView from "./components/PatchingView";

const TABS = ["logit lens", "attention", "patching"] as const;
type Tab = (typeof TABS)[number];

export default function App() {
  const [tab, setTab] = useState<Tab>("logit lens");
  const [info, setInfo] = useState<Info | null>(null);

  useEffect(() => {
    api.info().then(setInfo).catch(() => setInfo(null));
  }, []);

  return (
    <main>
      <header>
        <h1>glassbox</h1>
        <span className="model-badge">
          {info ? `${info.model} · ${info.n_layers} layers · ${info.n_heads} heads` : "connecting..."}
        </span>
      </header>
      <nav>
        {TABS.map((t) => (
          <button key={t} className={t === tab ? "tab active" : "tab"} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </nav>
      {tab === "logit lens" && <LogitLens />}
      {tab === "attention" && <AttentionView />}
      {tab === "patching" && <PatchingView />}
    </main>
  );
}
