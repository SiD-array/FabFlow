import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DashboardData, MetricId, PolicyId } from "../types";

const COLORS: Record<PolicyId, string> = {
  fifo: "#3d5a73",
  spt: "#1a7a6d",
  edd: "#0f5349",
  maskable_ppo: "#b86b24",
  dqn: "#8a4b16",
  cp_sat: "#101820",
};

interface Props {
  data: DashboardData;
}

export default function ResultsExplorer({ data }: Props) {
  const [metric, setMetric] = useState<MetricId>("weighted_tardiness");
  const [enabled, setEnabled] = useState<Record<PolicyId, boolean>>({
    fifo: true,
    spt: true,
    edd: true,
    maskable_ppo: true,
    dqn: true,
    cp_sat: false,
  });

  const metricMeta = data.metrics.find((m) => m.id === metric)!;

  const chartData = useMemo(() => {
    return data.policies
      .filter((p) => enabled[p])
      .map((policy) => {
        const stat = data.by_policy[policy]?.[metric];
        const mean = stat?.mean ?? 0;
        const low = stat?.ci_low;
        const high = stat?.ci_high;
        return {
          policy,
          label: data.policy_meta[policy].name,
          mean,
          ci:
            low != null && high != null
              ? `${low.toFixed(2)} – ${high.toFixed(2)}`
              : "n/a",
          fill: COLORS[policy],
        };
      });
  }, [data, enabled, metric]);

  const insight = useMemo(() => {
    const bestStochastic = data.experiment.best_stochastic_weighted_tardiness;
    if (metric === "weighted_tardiness" && bestStochastic) {
      const name =
        data.policy_meta[bestStochastic.policy as PolicyId]?.name ??
        bestStochastic.policy;
      return `On the full stochastic SimPy environment, ${name} leads weighted tardiness (mean ${bestStochastic.mean.toFixed(1)}). CP-SAT looks stronger only on its smaller deterministic model — leave it toggled off for an apples-to-apples view.`;
    }
    const sorted = [...chartData].sort((a, b) =>
      metricMeta.lowerBetter ? a.mean - b.mean : b.mean - a.mean
    );
    if (!sorted.length) return "Enable at least one policy to compare.";
    return `${sorted[0].label} currently leads on ${metricMeta.label.toLowerCase()} among the selected policies.`;
  }, [chartData, data, metric, metricMeta]);

  function toggle(policy: PolicyId) {
    setEnabled((prev) => ({ ...prev, [policy]: !prev[policy] }));
  }

  return (
    <div>
      <div className="controls">
        <div className="field">
          <label htmlFor="metric">Metric</label>
          <select
            id="metric"
            value={metric}
            onChange={(e) => setMetric(e.target.value as MetricId)}
          >
            {data.metrics.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Policies</label>
          <div className="policy-toggles">
            {data.policies.map((p) => (
              <button
                key={p}
                type="button"
                className={`policy-toggle${enabled[p] ? " is-on" : ""}`}
                onClick={() => toggle(p)}
              >
                {data.policy_meta[p].name}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="chart-shell">
        <ResponsiveContainer width="100%" height={340}>
          <BarChart
            data={chartData}
            margin={{ top: 12, right: 16, left: 8, bottom: 8 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(16,24,32,0.08)" />
            <XAxis dataKey="label" tick={{ fill: "#2a3844", fontSize: 12 }} />
            <YAxis tick={{ fill: "#2a3844", fontSize: 12 }} />
            <Tooltip
              contentStyle={{
                borderRadius: 10,
                border: "1px solid rgba(16,24,32,0.12)",
              }}
              formatter={(value: number | string, _name, item) => {
                const payload = item?.payload as { ci?: string } | undefined;
                const main =
                  typeof value === "number" ? value.toFixed(3) : String(value);
                return [
                  payload?.ci ? `${main} (95% CI ${payload.ci})` : main,
                  metricMeta.label,
                ];
              }}
            />
            <Bar dataKey="mean" radius={[8, 8, 0, 0]}>
              {chartData.map((entry) => (
                <Cell key={entry.policy} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <p className="insight">{insight}</p>

      <div className="challenge-grid" style={{ marginTop: "1.5rem" }}>
        {data.policies
          .filter((p) => enabled[p])
          .map((p) => (
            <div key={p} className="challenge-item">
              <h3>{data.policy_meta[p].name}</h3>
              <p>
                <strong>{data.policy_meta[p].family}.</strong>{" "}
                {data.policy_meta[p].blurb}
              </p>
            </div>
          ))}
      </div>
    </div>
  );
}
