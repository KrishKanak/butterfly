import { existsSync, readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

// SPEC §10 acceptance for the Timeline explorer: for every exported C and D episode and every
// decision, the tree, the decision panel, the candidate table and the fan readout (on the
// decision day, mid-way and the last day) match the FULL export, via replay/expected.py.
interface DecisionText { panel: Record<string, string>; readouts: Record<string, Record<string, string>> }
interface EpisodeText { tree: Record<string, string>; decisions: Record<string, DecisionText> }
const path = new URL("./generated/expected-timeline.json", import.meta.url);
const expected = existsSync(path) ? (JSON.parse(readFileSync(path, "utf8")) as Record<string, EpisodeText>) : {};

async function shown(page: Page, prefix: string): Promise<Record<string, string>> {
  const pairs = await page.locator(`main [data-testid^='${prefix}']`).evaluateAll((els) =>
    els.map((el) => [el.getAttribute("data-testid") ?? "", el.textContent.trim()] as const),
  );
  const ids = pairs.map(([id]) => id);
  expect(new Set(ids).size, "duplicate data-testid").toBe(ids.length);
  return Object.fromEntries(pairs);
}

for (const [episode, want] of Object.entries(expected)) {
  test(`timeline matches the export: ${episode}`, async ({ page }) => {
    await page.goto(`./#timeline/${episode}`);
    await expect(page.getByTestId("t-dec-title")).toBeVisible();
    for (const [day, dec] of Object.entries(want.decisions)) {
      await page.evaluate((h) => { window.location.hash = h; }, `#timeline/${episode}/${day}/${day}`);
      await expect(page.getByTestId("t-dec-title")).toHaveText(dec.panel["t-dec-title"] ?? "");
      const readDays = Object.keys(dec.readouts);
      if (readDays.length > 0) await expect(page.getByTestId("t-r-day")).toHaveText(`day ${day}`);
      const all = await shown(page, "t-");
      const wantAll = { ...want.tree, ...dec.panel, ...(dec.readouts[day] ?? {}) };
      expect(Object.keys(all).sort(), `decision ${day}`).toEqual(Object.keys(wantAll).sort());
      for (const [id, text] of Object.entries(wantAll)) expect.soft(all[id], `decision ${day}: ${id}`).toBe(text);
      for (const rd of readDays.filter((d) => d !== day)) {
        await page.evaluate((h) => { window.location.hash = h; }, `#timeline/${episode}/${day}/${rd}`);
        await expect(page.getByTestId("t-r-day")).toHaveText(`day ${rd}`);
        const r = await shown(page, "t-r-");
        const wr = dec.readouts[rd] ?? {};
        expect(Object.keys(r).sort(), `decision ${day}, day ${rd}`).toEqual(Object.keys(wr).sort());
        for (const [id, text] of Object.entries(wr)) expect.soft(r[id], `decision ${day}, day ${rd}: ${id}`).toBe(text);
      }
    }
  });
}

test("an unknown episode name is reported on the Timeline explorer", async ({ page }) => {
  await page.goto("./#timeline/no-such-episode");
  await expect(page.getByTestId("timeline-not-found")).toBeVisible();
});

test("the timeline does not scroll sideways on a 390 px screen", async ({ page }) => {
  const [episode] = Object.keys(expected);
  test.skip(!episode, "no episodes exported");
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto(`./#timeline/${episode ?? ""}`);
  await expect(page.getByTestId("t-dec-title")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("the measure shown is part of the link", async ({ page }) => {
  const [episode, want] = Object.entries(expected)[0] ?? [];
  test.skip(!episode || !want, "no episodes exported");
  const day = Object.keys(want?.decisions ?? {})[0] ?? "0";
  await page.goto(`./#timeline/${episode ?? ""}/${day}/${day}/unmet`);
  await expect(page.getByRole("button", { name: "Essential demand unmet" })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Money spent since the decision" }).click();
  await expect(page).toHaveURL(new RegExp(`#timeline/${episode ?? ""}/${day}/${day}/spend$`));
});
