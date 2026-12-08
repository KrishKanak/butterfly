import { existsSync, readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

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
