import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Upload, ShieldCheck } from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const initialForm = {
  timestamp: "",
  amount: "",
  customer_id: "",
  merchant_id: "",
  payment_channel: "Card",
  device_type: "unknown",
  ip_country: "unknown",
  old_balance: "",
  new_balance: "",
};

function FloatingField({ label, name, value, onChange, type = "text", required = false, options }) {
  return (
    <label className="floating-field">
      {options ? (
        <select name={name} value={value} onChange={onChange} required={required} aria-label={label}>
          {options.map((option) => <option key={option} value={option}>{option}</option>)}
        </select>
      ) : (
        <input
          name={name}
          value={value}
          onChange={onChange}
          type={type}
          required={required}
          placeholder=" "
          aria-label={label}
        />
      )}
      <span>{label}</span>
    </label>
  );
}

function RiskGauge({ probability }) {
  const percent = Math.round(probability * 100);
  return (
    <div className="gauge" aria-label={`Fraud probability ${percent}%`}>
      <svg viewBox="0 0 180 100" role="img">
        <path d="M18 90 A72 72 0 0 1 162 90" className="gauge-track" />
        <path
          d="M18 90 A72 72 0 0 1 162 90"
          className="gauge-value"
          pathLength="100"
          style={{ strokeDasharray: `${percent} 100` }}
        />
      </svg>
      <div className="gauge-number">{percent}<small>%</small></div>
    </div>
  );
}

export default function App() {
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState(null);
  const [batch, setBatch] = useState(null);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef(null);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((response) => response.ok ? response.json() : null)
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  function update(event) {
    setForm((current) => ({ ...current, [event.target.name]: event.target.value }));
  }

  async function submit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);
    const payload = {
      ...form,
      timestamp: form.timestamp || undefined,
      amount: Number(form.amount),
      old_balance: form.old_balance === "" ? undefined : Number(form.old_balance),
      new_balance: form.new_balance === "" ? undefined : Number(form.new_balance),
    };
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) throw new Error("The transaction could not be evaluated.");
      setResult(await response.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function upload(file) {
    if (!file) return;
    setBatch({ loading: true, data: null });
    const formData = new FormData();
    formData.append("file", file);
    try {
      const response = await fetch(`${API_BASE}/predict/batch`, { method: "POST", body: formData });
      if (!response.ok) throw new Error("Batch analysis could not be completed.");
      setBatch({ loading: false, data: await response.json() });
    } catch (err) {
      setBatch({ loading: false, error: err.message });
    }
  }

  function downloadResults() {
    if (!batch?.data?.results) return;
    const header = "row,fraud_probability,risk_tier,threshold_used\n";
    const rows = batch.data.results.map((item) =>
      [item.row, item.fraud_probability, item.risk_tier, item.threshold_used].join(","),
    ).join("\n");
    const url = URL.createObjectURL(new Blob([header + rows], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "fraud-results.csv";
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <main>
      <header className="hero">
        <div className="eyebrow"><ShieldCheck size={15} /> PRIVATE RISK INTELLIGENCE</div>
        <h1>Aurum <em>Fraud</em></h1>
        <p>Measure transaction risk with precision, restraint, and explainable intelligence.</p>
      </header>

      <section className="console" aria-label="Single transaction prediction">
        <form onSubmit={submit}>
          <fieldset>
            <legend>01 · Transaction</legend>
            <div className="grid two">
              <FloatingField label="Amount" name="amount" value={form.amount} onChange={update} type="number" required />
              <FloatingField label="Timestamp" name="timestamp" value={form.timestamp} onChange={update} type="datetime-local" />
            </div>
          </fieldset>
          <fieldset>
            <legend>02 · Parties</legend>
            <div className="grid two">
              <FloatingField label="Customer ID" name="customer_id" value={form.customer_id} onChange={update} required />
              <FloatingField label="Merchant ID" name="merchant_id" value={form.merchant_id} onChange={update} required />
            </div>
          </fieldset>
          <fieldset>
            <legend>03 · Channel & Device</legend>
            <div className="grid two">
              <FloatingField label="Payment Channel" name="payment_channel" value={form.payment_channel} onChange={update} options={["Card", "Mobile", "IBFT", "ATM", "unknown"]} />
              <FloatingField label="Device Type" name="device_type" value={form.device_type} onChange={update} />
            </div>
            <div className="grid two">
              <FloatingField label="IP Country" name="ip_country" value={form.ip_country} onChange={update} />
              <FloatingField label="Old Balance" name="old_balance" value={form.old_balance} onChange={update} type="number" />
            </div>
            <FloatingField label="New Balance" name="new_balance" value={form.new_balance} onChange={update} type="number" />
          </fieldset>
          <button className="primary" disabled={loading} type="submit">
            {loading ? <span className="spinner" /> : <>Evaluate transaction <ArrowUpRight size={17} /></>}
          </button>
        </form>

        {error && <div className="error" role="alert">{error}</div>}

        {loading && (
          <div className="skeleton" aria-label="Loading prediction">
            <div /><div /><div />
          </div>
        )}

        {result && (
          <article className="result" aria-live="polite">
            <div className="result-head">
              <div>
                <span className="label">Fraud probability</span>
                <RiskGauge probability={result.fraud_probability} />
              </div>
              <span className={`badge ${result.risk_tier.toLowerCase()}`}>{result.risk_tier} risk</span>
            </div>
            <div className="threshold">Operating threshold · {(result.threshold_used * 100).toFixed(1)}%</div>
            <h2>Contributing factors</h2>
            <ol className="factors">
              {result.top_features.map((factor) => (
                <li key={factor.name}>
                  <span>{factor.name.replaceAll("_", " ")}</span>
                  <p>{factor.explanation}</p>
                  <strong>{factor.contribution >= 0 ? "+" : ""}{factor.contribution.toFixed(3)}</strong>
                </li>
              ))}
            </ol>
          </article>
        )}
      </section>

      <section className="batch">
        <div>
          <span className="label">Collection review</span>
          <h2>Batch analysis</h2>
        </div>
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          role="button"
          tabIndex="0"
          aria-label="Upload a CSV file"
          onKeyDown={(event) => event.key === "Enter" && fileRef.current?.click()}
          onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => { event.preventDefault(); setDragging(false); upload(event.dataTransfer.files[0]); }}
          onClick={() => fileRef.current?.click()}
        >
          <Upload size={20} />
          <span>{batch?.loading ? "Analyzing collection…" : "Drop CSV or select file"}</span>
          <input ref={fileRef} type="file" accept=".csv,text/csv" onChange={(event) => upload(event.target.files[0])} />
        </div>
        {batch?.error && <div className="error" role="alert">{batch.error}</div>}
        {batch?.data && (
          <div className="batch-result">
            <span>{batch.data.summary.valid} valid · {batch.data.summary.invalid} invalid</span>
            <button type="button" onClick={downloadResults}>Download results</button>
          </div>
        )}
      </section>

      <footer>
        <span>Aurum Fraud Intelligence</span>
        <span>{health ? `Model ${health.model_version} · ${health.feature_count} features` : "Model unavailable"}</span>
        <a href={`${API_BASE}/health`} target="_blank" rel="noreferrer">Health</a>
      </footer>
    </main>
  );
}
