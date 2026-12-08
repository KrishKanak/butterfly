import { existsSync, readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

const bundlePath = new URL("../public/data/results.json", import.meta.url);
const isFixture = existsSync(bundlePath) && (JSON.parse(readFileSync(bundlePath, "utf8")) as { fixture: boolean }).fixture;

// SPEC §10 acceptance for the Agent console: for every exported B and D episode, each number
// and label shown matches the FULL export (exact engine replay), via replay/expected.py.
const path = new URL("./generated/expected-console.json", import.meta.url);
const expected = existsSync(path)
  ? (JSON.parse(readFileSync(path, "utf8")) as Record<string, Record<string, string>>)
  : {};

test("the console says so when nothing was exported", async ({ page }) => {
  test.skip(Object.keys(expected).length > 0, "episodes are exported");
  await page.goto("./#console");
  await expect(page.getByTestId("console-empty")).toBeVisible();
});

for (const [episode, want] of Object.entries(expected)) {
  test(`console matches the export: ${episode}`, async ({ page }) => {
    await page.goto(`./#console/${encodeURIComponent(episode)}`);
    await expect(page.getByTestId("c-score")).toBeVisible();
    const shown = await page.locator("main [data-testid^='c-']").evaluateAll((els) =>
      els.map((el) => [el.getAttribute("data-testid") ?? "", el.textContent.trim()] as const),
    );
    const ids = shown.map(([id]) => id);
    expect(new Set(ids).size, "duplicate data-testid").toBe(ids.length);
    const onPage = Object.fromEntries(shown);
    expect(Object.keys(onPage).sort()).toEqual(Object.keys(want).sort());
    for (const [id, text] of Object.entries(want)) expect.soft(onPage[id], id).toBe(text);
  });
}

test("an unknown episode name is reported, not replaced", async ({ page }) => {
  await page.goto("./#console/no-such-episode");
  await expect(page.getByTestId("console-not-found")).toBeVisible();
  await expect(page.getByTestId("c-score")).toHaveCount(0);
});

// The CI export (mock-faults arm) forces one fallback and one retry in every B and D
// episode; the console must show them as text, not only through colour.
test("fallback and retry decisions are rendered", async ({ page }) => {
  const withFallback = Object.entries(expected).filter(([, want]) => Object.keys(want).some((k) => k.endsWith("-fallback")));
  test.skip(!isFixture && withFallback.length === 0, "no fallback decision in this export");
  expect(withFallback.length, "the CI export must contain a fallback decision").toBeGreaterThan(0);
  for (const [episode, want] of withFallback) {
    await page.goto(`./#console/${encodeURIComponent(episode)}`);
    for (const id of Object.keys(want).filter((k) => k.endsWith("-fallback"))) {
      const day = id.slice(0, -"-fallback".length);
      await expect(page.getByTestId(`${day}-source`)).toHaveText("fallback to A+");
      await expect(page.getByTestId(id)).toBeVisible();
      await expect(page.getByTestId(id)).toContainText("invalid output");
      await expect(page.getByTestId(`${day}-m0-valid`)).toContainText("✗ rejected");
    }
    const retried = Object.entries(want).filter(([k, v]) => k.endsWith("-retries") && v !== "0");
    expect(retried.length, `${episode}: a decision with a retry`).toBeGreaterThan(0);
    for (const [id] of retried) {
      const day = id.slice(0, -"-retries".length);
      if (want[`${day}-source`] === "LLM") {
        await expect(page.getByTestId(`${day}-m0-valid`)).toContainText("✗ rejected");
        await expect(page.getByTestId(`${day}-m1-valid`)).toHaveText("valid");
      }
    }
  }
});
