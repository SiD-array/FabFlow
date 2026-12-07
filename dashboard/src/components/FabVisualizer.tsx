import { useMemo, useState } from "react";

const STATIONS = [
  {
    id: "lithography",
    label: "Lithography",
    x: 40,
    y: 60,
    detail:
      "Pattern transfer. In the standard route, lots revisit this station after deposition — a classic re-entrant fab flow.",
  },
  {
    id: "etch",
    label: "Etch",
    x: 250,
    y: 60,
    detail:
      "Material removal. Sequence-dependent setups apply when lot families change on a tool.",
  },
  {
    id: "deposition",
    label: "Deposition",
    x: 460,
    y: 60,
    detail:
      "Thin-film growth. Longer mean processing time makes this a frequent bottleneck under tight due dates.",
  },
  {
    id: "metrology",
    label: "Metrology",
    x: 250,
    y: 240,
    detail:
      "Measurement / inspection. Usually the final station before a lot completes.",
  },
] as const;

type StationId = (typeof STATIONS)[number]["id"];

const LOT_PATHS: Record<string, { cx: number; cy: number }[]> = {
  standard: [
    { cx: 95, cy: 110 },
    { cx: 305, cy: 110 },
    { cx: 515, cy: 110 },
    { cx: 305, cy: 110 },
    { cx: 305, cy: 290 },
  ],
  short: [
    { cx: 95, cy: 110 },
    { cx: 305, cy: 110 },
    { cx: 305, cy: 290 },
  ],
};

export default function FabVisualizer() {
  const [active, setActive] = useState<StationId>("lithography");
  const [route, setRoute] = useState<"standard" | "short">("standard");
  const station = STATIONS.find((s) => s.id === active)!;

  const pathD = useMemo(() => {
    const pts = LOT_PATHS[route];
    return pts
      .map((p, i) => `${i === 0 ? "M" : "L"} ${p.cx} ${p.cy}`)
      .join(" ");
  }, [route]);

  return (
    <div className="fab-layout">
      <div className="fab-stage" aria-label="Interactive fab floor diagram">
        <div className="controls" style={{ marginBottom: "0.75rem" }}>
          <div className="field">
            <label htmlFor="route">Route</label>
            <select
              id="route"
              value={route}
              onChange={(e) => setRoute(e.target.value as "standard" | "short")}
            >
              <option value="standard">Standard (re-entrant)</option>
              <option value="short">Short</option>
            </select>
          </div>
        </div>
        <svg className="fab-svg" viewBox="0 0 620 360" role="img">
          <title>Fab stations and lot route</title>
          <path className="route-path" d={pathD} />
          {STATIONS.map((s) => (
            <g
              key={s.id}
              className={`station${active === s.id ? " is-active" : ""}`}
              onClick={() => setActive(s.id)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") setActive(s.id);
              }}
              tabIndex={0}
              role="button"
              aria-pressed={active === s.id}
            >
              <rect x={s.x} y={s.y} width={120} height={100} rx={12} />
              <text x={s.x + 16} y={s.y + 36}>
                {s.label}
              </text>
              <text
                x={s.x + 16}
                y={s.y + 58}
                style={{ fontWeight: 500, fontSize: 11, fill: "#2a3844" }}
              >
                click to inspect
              </text>
            </g>
          ))}
          {LOT_PATHS[route].map((p, i) => (
            <circle
              key={`${route}-${i}`}
              className="lot-dot is-moving"
              cx={p.cx}
              cy={p.cy}
              r={6}
              style={{ animationDelay: `${i * 0.18}s` }}
            />
          ))}
        </svg>
      </div>

      <aside className="panel">
        <h3>{station.label}</h3>
        <p>{station.detail}</p>
        <div className="chip-row">
          <span className="chip">Setups</span>
          <span className="chip">Breakdowns</span>
          <span className="chip">Queueing</span>
          {route === "standard" && station.id === "lithography" ? (
            <span className="chip">Re-entrant visit</span>
          ) : null}
        </div>
        <p style={{ marginTop: "1rem" }}>
          Scheduling decisions happen when a machine is idle and eligible lots
          wait at its station. The agent (or heuristic) picks which lot to start
          next.
        </p>
      </aside>
    </div>
  );
}
