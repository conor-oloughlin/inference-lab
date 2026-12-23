import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { CompareRuns } from "./CompareRuns";
import { LiveMetrics } from "./LiveMetrics";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <header className="topbar">
      <div className="topbar-inner">
        <a className="brand" href="#top">
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
          Inference Lab
        </a>
        <nav aria-label="Performance lab">
          <a href="#live">Live metrics</a>
          <a href="#compare">Compare runs</a>
        </nav>
      </div>
    </header>
    <main id="top">
      <h1>Performance Lab</h1>
      <LiveMetrics />
      <CompareRuns />
    </main>
  </StrictMode>,
);
