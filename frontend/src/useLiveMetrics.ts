import { useEffect, useState } from "react";
import { acceptSnapshot, fetchSnapshot, initialLiveState, pollSettings } from "./metrics";

export function useLiveMetrics() {
  const [live, setLive] = useState(initialLiveState);

  useEffect(() => {
    let active = true;
    let nextPoll: number | undefined;
    let request: AbortController | undefined;

    async function poll() {
      request = new AbortController();
      const timeout = window.setTimeout(() => request?.abort(), pollSettings.timeoutMs);
      try {
        const snapshot = await fetchSnapshot(request.signal);
        const receivedAt = performance.now();
        if (active) setLive(current => acceptSnapshot(current, snapshot, receivedAt));
      } catch {
        if (active) setLive(current => ({ ...current, status: "disconnected" }));
      } finally {
        window.clearTimeout(timeout);
        if (active) nextPoll = window.setTimeout(poll, pollSettings.intervalMs);
      }
    }

    void poll();
    return () => {
      active = false;
      window.clearTimeout(nextPoll);
      request?.abort();
    };
  }, []);

  return live;
}
