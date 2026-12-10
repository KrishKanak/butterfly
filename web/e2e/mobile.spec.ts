import { expect, test } from "@playwright/test";

// Phone first screen (390 x 844): the nav is one line (brand + Menu button), and the plain intro
// and the pre-registered main result are visible without scrolling, before any table.
test.use({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });

test("the nav is one line with a Menu button that opens, navigates and closes", async ({ page }) => {
  await page.goto("./");
  const nav = page.getByRole("navigation", { name: "Pages" });
  const button = nav.getByRole("button", { name: "Menu" });
  await expect(button).toBeVisible();
  await expect(button).toHaveAttribute("aria-expanded", "false");
  await expect(nav.getByRole("link", { name: "World" })).toBeHidden();
  const navBox = await nav.boundingBox();
  expect(navBox?.height ?? 999).toBeLessThan(80); // one line: brand and button side by side

  await button.click();
  await expect(button).toHaveAttribute("aria-expanded", "true");
  await nav.getByRole("link", { name: "World" }).click();
  await expect(page).toHaveURL(/#world$/);
  await expect(button).toHaveAttribute("aria-expanded", "false");
  await expect(page.locator("main h1")).toHaveText("World");

  await button.click();
  await page.keyboard.press("Escape");
  await expect(button).toHaveAttribute("aria-expanded", "false");
  await expect(button).toBeFocused();
});

test("the first screen explains the project and shows the main finding before any table", async ({ page }) => {
  await page.goto("./");
  const fold = 844;
  const intro = page.locator("main .intro");
  const result = page.getByTestId("primary-diff");
  const verdict = page.getByTestId("primary-verdict");
  for (const el of [intro, result, verdict]) {
    await expect(el).toBeVisible();
    const box = await el.boundingBox();
    expect((box?.y ?? fold) + (box?.height ?? 0)).toBeLessThanOrEqual(fold);
  }
  const firstTable = await page.locator("main table").first().boundingBox();
  const verdictBox = await verdict.boundingBox();
  expect(firstTable?.y ?? fold).toBeGreaterThan((verdictBox?.y ?? 0) + (verdictBox?.height ?? 0));
});

test("wide screens show the links inline and no Menu button", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("./");
  const nav = page.getByRole("navigation", { name: "Pages" });
  await expect(nav.getByRole("button", { name: "Menu" })).toBeHidden();
  await expect(nav.getByRole("link", { name: "Agent console" })).toBeVisible();
});
