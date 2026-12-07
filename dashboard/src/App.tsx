import { useEffect, useState } from "react";
import DecisionPlayground from "./components/DecisionPlayground";
import FabVisualizer from "./components/FabVisualizer";
import ResultsExplorer from "./components/ResultsExplorer";
import type { DashboardData } from "./types";

export default function App() {
  const [data, setData] = useState<DashboardData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/data/dashboard_data.json")
      .then(async (res) => {
        if (!res.ok) throw new Error(`Failed to load data (${res.status})`);
        return res.json() as Promise<DashboardData>;
      })
      .then((json) => {
        if (!cancelled) setData(json);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (error) {
    return (
      <div className="error">
        <h1>Could not load experiment data</h1>
        <p>{error}</p>
      </div>
    );
  }

  if (!data) {
    return <div className="loading">Loading FabFlow dashboard…</div>;
  }

  return (
    <>
      <header className="site-header">
        <div className="site-header__inner">
          <a className="brand-mark" href="#top">
            FabFlow
          </a>
          <nav className="nav" aria-label="Primary">
            <a href="#challenge">Challenge</a>
            <a href="#fab">Fab floor</a>
            <a href="#decisions">Decisions</a>
            <a href="#results">Results</a>
            <a href="#tradeoffs">Trade-offs</a>
            <a href="#start">Run it</a>
          </nav>
        </div>
      </header>

      <main id="top">
        <section className="hero" aria-label="Hero">
          <div className="hero__visual" aria-hidden="true" />
          <div className="hero__content">
            <h1 className="hero__brand">FabFlow</h1>
            <p className="hero__headline">
              Watch a semiconductor fab decide what to process next.
            </p>
            <p className="hero__lede">
              An interactive tour of discrete-event simulation, action-masked
              reinforcement learning, dispatching heuristics, and OR-Tools
              CP-SAT — using real experiment outputs from this repository.
            </p>
            <div className="cta-row">
              <a className="btn btn-primary" href="#fab">
                Explore the fab
              </a>
              <a className="btn btn-ghost" href="#results">
                Compare strategies
              </a>
            </div>
          </div>
        </section>

        <section className="section" id="challenge">
          <h2 className="section__title">Why fab scheduling is hard</h2>
          <p className="section__lede">
            Lots revisit tools, due dates compete with utilization, and machines
            fail. Exact optimization does not scale to the full stochastic plant,
            while simple rules can be myopic.
          </p>
          <div className="challenge-grid">
            <div className="challenge-item">
              <h3>Re-entrant flows</h3>
              <p>
                A lot may return to lithography after deposition, so yesterday’s
                queue logic collides with today’s new arrivals.
              </p>
            </div>
            <div className="challenge-item">
              <h3>Uncertainty</h3>
              <p>
                Processing times are noisy and tools break. Policies must react,
                not just open a static Gantt chart.
              </p>
            </div>
            <div className="challenge-item">
              <h3>Invalid actions</h3>
              <p>
                Most lot–machine pairs are illegal at any moment. Action masking
                keeps learning focused on feasible decisions.
              </p>
            </div>
          </div>
        </section>

        <section className="section" id="fab">
          <h2 className="section__title">Inside the simulated fab</h2>
          <p className="section__lede">
            Four stations, parallel tools, setups, and breakdowns. Click a
            station and switch routes to see the re-entrant path.
          </p>
          <FabVisualizer />
        </section>

        <section className="section" id="decisions">
          <h2 className="section__title">How a scheduling decision works</h2>
          <p className="section__lede">
            At each idle machine with a non-empty eligible queue, the controller
            selects a lot index. Masks remove illegal choices before the policy
            acts.
          </p>
          <DecisionPlayground />
        </section>

        <section className="section" id="results">
          <h2 className="section__title">Experiment results</h2>
          <p className="section__lede">
            Metrics from evaluation seeds{" "}
            {data.experiment.seeds.join(", ")}. Toggle policies and metrics —
            hover a bar to see the mean and 95% confidence interval.
          </p>
          <ResultsExplorer data={data} />
        </section>

        <section className="section" id="tradeoffs">
          <h2 className="section__title">Heuristics, RL, and optimization</h2>
          <p className="section__lede">
            Each family answers a different question. FabFlow keeps them
            comparable without pretending they solve identical models.
          </p>
          <div className="panel" style={{ overflowX: "auto" }}>
            <table className="tradeoff-table">
              <thead>
                <tr>
                  <th>Approach</th>
                  <th>Strength</th>
                  <th>Limitation</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>FIFO / SPT / EDD</td>
                  <td>Fast, interpretable, strong baselines under due-date pressure</td>
                  <td>Myopic; no look-ahead across stochastic futures</td>
                </tr>
                <tr>
                  <td>MaskablePPO / DQN</td>
                  <td>Learns reactive policies with masks / valid-action selection</td>
                  <td>Needs training budget; sensitive to reward design</td>
                </tr>
                <tr>
                  <td>CP-SAT</td>
                  <td>Optimal or proven-feasible on small deterministic instances</td>
                  <td>Model omits breakdowns and sequence-dependent setups</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="section" id="start">
          <h2 className="section__title">Run the project</h2>
          <p className="section__lede">
            Reproduce baselines, training, and this dashboard from the repo root.
          </p>
          <div className="stack">
            <div className="step">
              <div className="step__n">1</div>
              <div>
                <strong>Install Python deps</strong>
                <p className="code">pip install -r requirements.txt &amp;&amp; pip install -e .</p>
              </div>
            </div>
            <div className="step">
              <div className="step__n">2</div>
              <div>
                <strong>Train &amp; evaluate</strong>
                <p className="code">
                  python scripts/train_all.py --config config/experiment.yaml
                  {"\n"}
                  python scripts/evaluate_all.py --config config/experiment.yaml
                </p>
              </div>
            </div>
            <div className="step">
              <div className="step__n">3</div>
              <div>
                <strong>Launch this dashboard</strong>
                <p className="code">
                  cd dashboard
                  {"\n"}
                  npm install
                  {"\n"}
                  npm run dev
                </p>
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        FabFlow — reinforcement learning for semiconductor fab scheduling. Results
        shown here are from executed experiments in <code>results/</code>.
      </footer>
    </>
  );
}
