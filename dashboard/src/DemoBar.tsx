import { useEffect, useState } from "react";
import { getScenario, setScenario } from "./api";

const SCENARIOS = {
  normal: "Normal texts",
  typos: "Typos",
  cut_off: "Cut-off texts",
  tweets: "Tweets",
  long_reviews: "Long reviews",
};

/** Buttons that change what the model receives. Only shown with ?demo, for demo/live_demo.py. */
export function DemoBar() {
  const [active, setActive] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  // The server says which one is on, so the buttons are right after a reload too
  const update = (answer: Promise<{ scenario: string }>) =>
    answer.then(
      ({ scenario }) => {
        setActive(scenario);
        setFailed(false);
      },
      () => setFailed(true),
    );
  useEffect(() => {
    update(getScenario());
  }, []);

  return (
    <section className="card demo">
      <strong>Break the model: send it</strong>
      <div className="choices" role="group" aria-label="Kind of texts">
        {Object.entries(SCENARIOS).map(([name, text]) => (
          <button key={name} aria-pressed={name === active} onClick={() => update(setScenario(name))}>
            {text}
          </button>
        ))}
      </div>
      <span className="muted">
        {failed
          ? "These buttons need demo/live_demo.py."
          : "Replayed real predictions, 40 per second; latency is made up."}
      </span>
    </section>
  );
}
