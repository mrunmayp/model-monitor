import { useCallback, useEffect, useState } from "react";

/** Calls `load` now and then again `interval` ms after each answer. Old data stays visible while
 * new data loads or when a request fails. `load` must keep its identity (useCallback). */
export function usePolling<T>(load: (signal: AbortSignal) => Promise<T>, interval: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;

    async function run() {
      if (!document.hidden) {
        try {
          const result = await load(controller.signal);
          if (controller.signal.aborted) return;
          setData(result);
          setError(null);
        } catch (e) {
          if (controller.signal.aborted) return; // the user picked something else meanwhile
          setError(e as Error);
        }
      }
      // setTimeout after the answer, not setInterval: slow requests can't pile up
      timer = setTimeout(run, interval);
    }

    run();
    // Runs when `load` changes or the page closes, so a slow old answer can't replace a new one
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [load, interval, attempt]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return { data, error, retry };
}
