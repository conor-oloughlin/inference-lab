import { expect, test } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const fixture = (name: string) => fileURLToPath(new URL(`../../tests/fixtures/benchmark/${name}`, import.meta.url));
const baseline = (name: string) => fileURLToPath(new URL(`../../benchmarks/baselines/m2-max-smollm2-135m/${name}`, import.meta.url));

test("opens the built lab, shows live activity, and recovers from stale and disconnected periods", async ({ page, request }, testInfo) => {
  const errors: Error[] = [];
  page.on("pageerror", error => errors.push(error));
  await page.goto("/lab");
  await expect(page.getByRole("heading", { name: "Performance Lab" })).toBeVisible();
  const status = page.getByRole("status").filter({ hasText: /^(Live|Stale|Disconnected)$/ });
  await expect(status).toHaveText("Live");
  await expect(page.getByRole("row", { name: "Successful 0" })).toBeVisible();
  const completion = await request.post("/v1/completions", {
    data: { model: "local-model", prompt: "Hi", max_tokens: 2 },
  });
  expect(completion.ok()).toBe(true);
  await expect(page.getByRole("row", { name: "Successful 1" })).toBeVisible();
  await expect(page.locator(".recharts-surface")).toHaveCount(2);
  await page.screenshot({ path: testInfo.outputPath("desktop-live.png"), fullPage: true });

  const endpoint = "**/api/lab/metrics";
  const snapshot = await (await request.get("/api/lab/metrics")).json();
  await page.route(endpoint, route => route.fulfill({ json: snapshot }));
  await expect(status).toHaveText("Stale", { timeout: 12_000 });
  await expect(page.getByText(/Showing the last recorded values/)).toBeVisible();
  await page.unroute(endpoint);
  await expect(status).toHaveText("Live");
  await page.route(endpoint, route => route.abort());
  await expect(status).toHaveText("Disconnected");
  await expect(page.getByRole("row", { name: "Successful 1" })).toBeVisible();
  await page.unroute(endpoint);
  await expect(status).toHaveText("Live");
  expect(errors).toEqual([]);
});

test("compares fixture and real exports locally at desktop and phone widths", async ({ page }, testInfo) => {
  const browserRequests: { path: string; method: string; hasBody: boolean }[] = [];
  page.on("request", request => browserRequests.push({
    path: new URL(request.url()).pathname,
    method: request.method(),
    hasBody: request.postData() !== null,
  }));
  await page.goto("/lab");
  await expect(page.getByRole("status").filter({ hasText: /^Live$/ })).toBeVisible();
  await page.getByRole("link", { name: "Compare runs" }).click();
  const referencePicker = page.getByLabel("Choose reference JSON");
  await referencePicker.focus();
  await expect(referencePicker).toBeFocused();
  const pickerOpened = page.waitForEvent("filechooser");
  await page.keyboard.press("Space");
  await (await pickerOpened).setFiles(fixture("run-concurrency-1.json"));
  await page.getByLabel("Choose candidate JSON").setInputFiles(fixture("run-concurrency-4.json"));
  await expect(page.getByRole("table", { name: "Measurement results" })).toBeVisible();
  await expect(page.getByRole("row", { name: "Successful requests 1 req/s 0.5 req/s −50%" })).toBeVisible();
  await expect(page.getByRole("row", { name: /Output tokens.*2 tok\/s.*Unavailable/ })).toBeVisible();
  await expect(page.getByRole("row", { name: "Concurrency Changed 1 4" })).toBeVisible();
  await expect(page.getByRole("row", { name: "Device cpu Unavailable" })).toBeVisible();

  await page.getByLabel("Replace candidate JSON").setInputFiles({
    name: "new-schema.json", mimeType: "application/json", buffer: Buffer.from('{"schema_version":2}'),
  });
  await expect(page.getByRole("alert")).toContainText("version 2 is unsupported");
  await expect(page.getByText("run-concurrency-4.json")).toBeVisible();
  await expect(page.getByRole("table", { name: "Measurement results" })).toBeVisible();

  const reference = JSON.parse(await readFile(fixture("run-concurrency-1.json"), "utf8"));
  await page.getByLabel("Replace candidate JSON").setInputFiles({
    name: "other-workload.json", mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({ ...reference, workload: { ...reference.workload, sha256: "a".repeat(64) } })),
  });
  await expect(page.getByText("These runs used different workload files.")).toBeVisible();

  await page.getByLabel("Replace reference JSON").setInputFiles(baseline("concurrency-1.json"));
  await page.getByLabel("Replace candidate JSON").setInputFiles(baseline("concurrency-4.json"));
  await expect(page.getByRole("row", { name: "Device mps mps" })).toBeVisible();
  await expect(page.getByRole("row", { name: "Precision float16 float16" })).toBeVisible();
  await expect(page.getByText("These runs used different workload files.")).toBeHidden();

  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByRole("heading", { name: "Compare runs" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.getByRole("link", { name: "Compare runs" }).click();
  await expect(page.getByRole("heading", { name: "Compare runs" })).toBeInViewport();
  await page.screenshot({ path: testInfo.outputPath("phone-compare.png") });
  expect(browserRequests.some(request => request.path === "/api/lab/metrics")).toBe(true);
  expect(browserRequests.every(request => request.method === "GET" && !request.hasBody &&
    (request.path === "/lab" || request.path.startsWith("/lab/assets/") || request.path === "/api/lab/metrics"))).toBe(true);
});

test("renders live batch and cache utilization and compares scheduler settings", async ({ page }) => {
  const engine = {
    scheduler: "continuous", max_batch_size: 4, batch_window_ms: 0,
    prefill_chunk_tokens: 128, kv_allocated_bytes: 188743680,
  };
  await page.route("**/api/lab/metrics", async route => {
    const response = await route.fetch();
    await route.fulfill({ json: {
      ...await response.json(),
      engine: { ...engine, active_sequences: 2, kv_used_tokens: 2048, kv_capacity_tokens: 8192 },
    } });
  });
  await page.goto("/lab");
  const panel = page.getByRole("region", { name: "Scheduler utilization" });
  await expect(panel).toContainText("2 / 4");
  await expect(panel).toContainText("25%");
  await expect(panel).toContainText("180 MiB reserved");
  const run = JSON.parse(await readFile(fixture("run-concurrency-1.json"), "utf8"));
  run.measurement.engine = {
    ...engine, mean_kv_utilization: 0.25, mean_batch_size: 2, mean_first_token_ms: 20,
    mean_inter_token_ms: 10, mean_queue_wait_ms: 1, prefill_tokens_per_second: 20, decode_tokens_per_second: 8,
  };
  await page.getByLabel("Choose candidate JSON").setInputFiles({
    name: "continuous.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(run)),
  });
  run.measurement.engine.scheduler = "fixed";
  await page.getByLabel("Choose reference JSON").setInputFiles({
    name: "fixed.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(run)),
  });
  await expect(page.getByRole("row", { name: "Scheduler Changed fixed continuous" })).toBeVisible();
  await expect(page.getByRole("row", { name: /Mean first token.*20 ms/ })).toBeVisible();
});
