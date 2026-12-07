export type MetricId =
  | "weighted_tardiness"
  | "makespan"
  | "mean_tardiness"
  | "on_time_rate"
  | "mean_utilization"
  | "throughput"
  | "mean_waiting_time"
  | "mean_flow_time";

export type PolicyId =
  | "fifo"
  | "spt"
  | "edd"
  | "maskable_ppo"
  | "dqn"
  | "cp_sat";

export interface MetricStat {
  mean: number;
  std: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n: number;
}

export interface DashboardData {
  summary: Array<Record<string, unknown>>;
  by_policy: Record<string, Partial<Record<MetricId, MetricStat>>>;
  raw: Array<Record<string, unknown>>;
  improvement_vs_fifo: Array<Record<string, unknown>>;
  experiment: {
    seeds: number[];
    policies_evaluated: string[];
    incomplete: string[];
    best_by_weighted_tardiness?: {
      policy: string;
      mean: number;
      ci_low: number;
      ci_high: number;
    };
    best_stochastic_weighted_tardiness?: {
      policy: string;
      mean: number;
      ci_low: number;
      ci_high: number;
    };
  };
  policies: PolicyId[];
  metrics: Array<{ id: MetricId; label: string; lowerBetter: boolean }>;
  policy_meta: Record<
    PolicyId,
    { name: string; family: string; blurb: string }
  >;
}
