import type { Level } from "./api";

type Look = "good" | "warning" | "critical" | "neutral";

/** Always a symbol and a word, never color alone (color blindness, black-and-white print). */
export function Status({ look, children }: { look: Look; children: string }) {
  const symbol = { good: "✓", warning: "!", critical: "✕", neutral: "–" }[look];
  return (
    <span className="status">
      <span className={`symbol ${look}`} aria-hidden="true">
        {symbol}
      </span>
      {children}
    </span>
  );
}

const LEVELS: Record<Level, [Look, string]> = {
  stable: ["good", "Stable"],
  moderate: ["warning", "Changed"],
  major: ["critical", "Changed a lot"],
  not_enough_data: ["neutral", "Not enough data"],
};

export function LevelStatus({ level }: { level: Level }) {
  const [look, text] = LEVELS[level];
  return <Status look={look}>{text}</Status>;
}
