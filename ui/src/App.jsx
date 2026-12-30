import React, { useMemo, useRef, useState } from "react";

const API = "http://127.0.0.1:8000";

export default function App() {
  const [problem, setProblem] = useState("Design a resilient distributed rate limiter.");
  const [config, setConfig] = useState({ K: 2, max_depth: 2, max_iterations: 20, model: "sl", seed: 0 });
  const [runId, setRunId] = useState(null);
  const [events, setEvents] = useState([]);
  const [nodes, setNodes] = useState({});
  const [selected, setSelected] = useState(null);
  const [gate, setGate] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [finished, setFinished] = useState(null);
  const [fact, setFact] = useState("");
  const source = useRef(null);

  function consume(event) {
    const value = JSON.parse(event.data);
    setEvents((old) => [...old, value]);
    if (value.type === "expand") {
      setNodes((old) => {
        const next = { ...old };
        (value.payload.children || value.payload.child_ids.map((node_id) => ({ node_id }))).forEach((child) => {
          next[child.node_id] = { ...(next[child.node_id] || {}), ...child, id: child.node_id, parent: value.payload.parent_id };
        });
        return next;
      });
    }
    if (["score", "select"].includes(value.type) && value.node_id != null) {
      setNodes((old) => ({ ...old, [value.node_id]: { ...(old[value.node_id] || {}), id: value.node_id, ...value.payload } }));
    }
    if (value.type === "gate_status") setGate(value.payload);
    if (value.type === "commit") setAnswer(value.payload.answer);
    if (value.type === "run_finished") setFinished(value.payload);
  }

  async function start() {
    source.current?.close(); setEvents([]); setNodes({}); setGate(null); setAnswer(null); setFinished(null);
    const response = await fetch(`${API}/runs`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ problem, config }) });
    const { run_id } = await response.json(); setRunId(run_id);
    const stream = new EventSource(`${API}/runs/${run_id}/events`); source.current = stream;
    const types = ["run_started", "select", "expand", "soc", "score", "backprop", "contradiction", "adversarial", "gate_status", "command_applied", "command_rejected", "commit", "run_finished", "error"];
    types.forEach((type) => stream.addEventListener(type, consume));
  }

  async function command(type, payload = {}) {
    if (!runId) return;
    await fetch(`${API}/runs/${runId}/commands`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ type, payload }) });
  }

  const nodeList = useMemo(() => Object.values(nodes).sort((a, b) => a.id - b.id), [nodes]);
  const scores = events.filter((event) => event.type === "score");
  const stream = events.filter((event) => ["select", "soc", "contradiction", "adversarial", "gate_status", "command_applied"].includes(event.type));

  return <main>
    <header><div><span className="eyebrow">LOCAL REASONING SYSTEM</span><h1>SalluLLM</h1></div><span className={`status ${finished?.status || (runId ? "running" : "idle")}`}>{finished?.status || (runId ? "running" : "idle")}</span></header>
    <section className="start card">
      <textarea value={problem} onChange={(e) => setProblem(e.target.value)} />
      <label>K<input type="number" value={config.K} onChange={(e) => setConfig({ ...config, K: +e.target.value })}/></label>
      <label>Depth<input type="number" value={config.max_depth} onChange={(e) => setConfig({ ...config, max_depth: +e.target.value })}/></label>
      <label>Iterations<input type="number" value={config.max_iterations} onChange={(e) => setConfig({ ...config, max_iterations: +e.target.value })}/></label>
      <label>Model<input value={config.model} onChange={(e) => setConfig({ ...config, model: e.target.value })}/></label>
      <button onClick={start}>Start run</button>
    </section>
    <section className="grid">
      <article className="card tree"><h2>Reasoning tree</h2><div className="nodes">{nodeList.map((node) => <button key={node.id} className={selected === node.id ? "node selected" : "node"} onClick={() => setSelected(node.id)}><b>#{node.id}</b><span>{node.composite == null ? "pending" : node.composite.toFixed(2)}</span></button>)}</div>
        <div className="node-detail">{selected && nodes[selected]?.step_text}</div><div className="controls"><button disabled={!selected} onClick={() => command("boost", { node_id: selected, delta: .2 })}>Boost</button><button disabled={!selected} onClick={() => command("prune", { node_id: selected })}>Prune</button></div>
      </article>
      <article className="card feed"><h2>Live stream</h2>{stream.map((event) => <div className={`event ${event.type}`} key={event.seq}><time>#{event.seq}</time><b>{event.type}</b><pre>{JSON.stringify(event.payload, null, 2)}</pre></div>)}</article>
      <article className="card"><h2>Scores</h2>{scores.map((event) => <div className="score" key={event.seq}><b>Node {event.node_id}</b><span>{event.payload.composite?.toFixed(3) ?? "judge failed"}</span><small>{event.payload.rationale}</small></div>)}</article>
      <article className="card"><h2>Commitment gate</h2>{gate ? <><div className={gate.open ? "gate open" : "gate locked"}>{gate.open ? "OPEN" : "LOCKED"}</div>{Object.entries(gate.conditions).map(([key, met]) => <p key={key}>{met ? "✓" : "○"} {key}</p>)}<small>{gate.adversarial_outcome}</small></> : <p>Waiting for engine state…</p>}</article>
    </section>
    <section className="card human"><h2>Human controls</h2><input placeholder="Inject a required fact" value={fact} onChange={(e) => setFact(e.target.value)}/><button onClick={() => { command("inject", { text: fact }); setFact(""); }}>Inject</button><button onClick={() => command("pause")}>Pause</button><button onClick={() => command("resume")}>Resume</button><button className="danger" onClick={() => command("stop")}>Stop</button></section>
    <section className="card answer"><h2>{answer ? "Committed answer" : finished?.status === "incomplete" ? "Incomplete run" : "Answer"}</h2>{answer ? <pre>{answer}</pre> : finished ? <p>No committed answer. Missing: {finished.missing_conditions?.join(", ")}</p> : <p>The answer appears only after the gate opens.</p>}</section>
  </main>;
}
