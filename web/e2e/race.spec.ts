import { existsSync, readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

// SPEC §10 (v0.5) acceptance for the city view and planner race: every number shown on every
// day matches the FULL export of each episode, via replay/expected.py (expected_city).
const path = new URL("./generated/expected-city.json", import.meta.url);
const expected = existsSync(path)
  ? (JSON.parse(readFileSync(path, "utf8")) as Record<string, Record<string, Record<string, string>>>)
  : {};
const RACE = ["Aplus", "B", "C", "D"];
const worlds = [...new Set(Object.keys(expected).map((k) => k.split("-").slice(0, -1).join("-")))];

async function shown(page: Page): Promise<Record<string, string>> {
  const pairs = await page.locator("main [data-testid^='r-']").evaluateAll((els) =>
    els.map((el) => [el.getAttribute("data-testid") ?? "", el.textContent.trim()] as const),
  );
  const ids = pairs.map(([id]) => id);
  expect(new Set(ids).size, "duplicate data-testid").toBe(ids.length);
  return Object.fromEntries(pairs);
}

for (const world of worlds) {
  const eps = RACE.map((v) => expected[`${world}-${v}`]);
  if (eps.some((e) => e === undefined)) continue;
  test(`race matches the exports on every day: ${world}`, async ({ page }) => {
    await page.goto(`./#race/${world}/0`);
    await expect(page.getByTestId("r-day")).toHaveText("day 0");
    const days = Object.keys(eps[0] ?? {});
    for (const day of days) {
      await page.evaluate((h) => { window.location.hash = h; }, `#race/${world}/${day}`);
      await expect(page.getByTestId("r-day")).toHaveText(`day ${day}`);
      const want: Record<string, string> = { "r-day": `day ${day}` };
      for (const e of eps) Object.assign(want, e?.[day] ?? {});
      const got = await shown(page);
      expect(Object.keys(got).sort(), `day ${day}`).toEqual(Object.keys(want).sort());
      for (const [id, text] of Object.entries(want)) expect.soft(got[id], `day ${day}: ${id}`).toBe(text);
    }
  });
}

test("the city view matches the export for every episode (first, middle and last day)", async ({ page }) => {
  for (const [episode, byDay] of Object.entries(expected)) {
    const days = Object.keys(byDay);
    for (const day of [days[0], days[Math.floor(days.length / 2)], days[days.length - 1]]) {
      if (day === undefined) continue;
      await page.goto(`./#city/${episode}/${day}`);
      await expect(page.getByTestId("r-day")).toHaveText(`day ${day}`);
      const want = { "r-day": `day ${day}`, ...(byDay[day] ?? {}) };
      const got = await shown(page);
      expect(Object.keys(got).sort(), `${episode} day ${day}`).toEqual(Object.keys(want).sort());
      for (const [id, text] of Object.entries(want)) expect.soft(got[id], `${episode} day ${day}: ${id}`).toBe(text);
    }
  }
});

test("play advances the shared day and pause stops it", async ({ page }) => {
  test.skip(worlds.length === 0, "no episodes exported");
  await page.goto(`./#race/${worlds[0] ?? ""}/0`);
  await page.getByRole("button", { name: "▶ Play" }).click();
  await expect(page.getByTestId("r-day")).toHaveText("day 2", { timeout: 5000 });
  await page.getByRole("button", { name: "❚❚ Pause" }).click();
  const stopped = await page.getByTestId("r-day").textContent();
  await page.waitForTimeout(1000);
  await expect(page.getByTestId("r-day")).toHaveText(stopped ?? "");
});

test("unknown names are reported on the race and city pages", async ({ page }) => {
  await page.goto("./#race/no-such-world/0");
  await expect(page.getByTestId("race-not-found")).toBeVisible();
  await page.goto("./#city/no-such-episode/0");
  await expect(page.getByTestId("race-not-found")).toBeVisible();
});

test("the race page does not scroll sideways on a 390 px screen", async ({ page }) => {
  test.skip(worlds.length === 0, "no episodes exported");
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto(`./#race/${worlds[0] ?? ""}/40`);
  await expect(page.getByTestId("r-day")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
