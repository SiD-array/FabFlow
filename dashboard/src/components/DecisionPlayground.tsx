import { useMemo, useState } from "react";

const LOTS = [
  { id: 0, station: "lithography", waiting: true },
  { id: 1, station: "etch", waiting: true },
  { id: 2, station: "lithography", waiting: true },
  { id: 3, station: "deposition", waiting: false },
  { id: 4, station: "metrology", waiting: true },
  { id: 5, station: "lithography", waiting: true },
  { id: 6, station: "etch", waiting: false },
  { id: 7, station: "lithography", waiting: true },
  { id: 8, station: "deposition", waiting: true },
  { id: 9, station: "lithography", waiting: false },
];

export default function DecisionPlayground() {
  const pendingStation = "lithography";
  const [picked, setPicked] = useState<number | null>(null);

  const mask = useMemo(
    () =>
      LOTS.map(
        (lot) => lot.waiting && lot.station === pendingStation
      ),
    []
  );

  return (
    <div className="decision-grid">
      <div className="panel">
        <h3>Action masking</h3>
        <p>
          The pending machine is <strong>{pendingStation}</strong>. Only waiting
          lots already at that station are legal. Invalid actions are masked for
          MaskablePPO and blocked via valid-action selection for DQN.
        </p>
        <div className="mask-board" aria-label="Lot action mask">
          {LOTS.map((lot, i) => {
            const valid = mask[i];
            return (
              <button
                key={lot.id}
                type="button"
                className={`mask-cell ${valid ? "valid" : "invalid"}${
                  picked === lot.id ? " is-picked" : ""
                }`}
                disabled={!valid}
                onClick={() => setPicked(lot.id)}
                title={
                  valid
                    ? `Lot ${lot.id} is eligible`
                    : `Lot ${lot.id} blocked (${lot.waiting ? lot.station : "busy/done"})`
                }
              >
                L{lot.id}
              </button>
            );
          })}
        </div>
      </div>

      <div className="panel">
        <h3>What just happened</h3>
        {picked === null ? (
          <p>
            Click a teal cell to dispatch that lot. Struck-through cells are
            illegal: wrong station, not waiting, or already finished.
          </p>
        ) : (
          <p>
            Selected <strong>lot {picked}</strong> for{" "}
            <strong>{pendingStation}</strong>. The simulator would now apply
            setup (if the previous family differs), sample a processing time,
            then advance to the next idle decision point.
          </p>
        )}
        <div className="chip-row">
          <span className="chip">Observation: queues, slack, setups</span>
          <span className="chip">Reward: tardiness + throughput balance</span>
        </div>
      </div>
    </div>
  );
}
