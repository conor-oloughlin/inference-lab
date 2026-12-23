import { defineConfig } from "@playwright/test";

const baseURL = "http://127.0.0.1:8765";

export default defineConfig({
  testDir: "tests",
  use: { baseURL, channel: process.env.LAB_BROWSER_CHANNEL },
  webServer: {
    command: "python tests/serve_lab.py",
    env: { PYTHONPATH: "../src:../tests" },
    url: `${baseURL}/lab`,
    reuseExistingServer: false,
  },
});
