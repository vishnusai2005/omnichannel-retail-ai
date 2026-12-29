import { chromium } from "playwright";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({ viewport: { width: 1420, height: 960 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("response", (r) => {
  if (r.status() >= 400 && !r.url().includes("favicon")) errors.push(r.url());
});
const click = async (name) =>
  page.getByRole("button", { name, exact: true }).first().click();
const wait = async (text) =>
  page.getByText(text, { exact: false }).first().waitFor({ timeout: 10000 });
const snap = async (key) => {
  await page.waitForTimeout(1100);
  await page.screenshot({
    path: (process.env.SCREENSHOTS || "../.local/checks/") + key + ".png",
    fullPage: true,
  });
};
try {
  await page.goto("http://127.0.0.1:8765/");
  await wait("67,501,979");
  await snap("overview");
  await click("Next day");
  await click("Hour");
  await wait("busiest hour");
  await click("Day");
  await click("Event patterns");
  await wait("Leading categories");
  await click("Journeys");
  await wait("Next action");
  assert.equal(
    await page.getByText("Next channel · simulation only").count(),
    0,
  );
  await click("B · Simulated");
  await wait("Next channel");
  let key = await page.locator("select").first().inputValue();
  let pred = await (
    await page.request.post("http://127.0.0.1:8765/predict", {
      data: { id: key },
    })
  ).json();
  for (const v of Object.values(pred.action))
    await wait((v * 100).toFixed(1) + "%");
  await snap("journey");
  await page.getByText("Compare earlier forecasts").click();
  await wait("Here’s how three versions");
  await page.getByRole("cell", { name: "Current", exact: true }).waitFor();
  await click("See what happened");
  await wait("Recorded follow-up");
  await click("Hide follow-up");
  await page.locator(".step summary").first().click();
  await snap("history");
  await click("A · Observed");
  await wait("Next action");
  await click("Explanations");
  await wait("Integration residual");
  const observed = page.waitForResponse(
    (r) => r.url().endsWith("/explain") && r.status() === 200,
  );
  await click("B · Simulated");
  await observed;
  await wait("Integration residual");
  await wait("top action prediction");
  await click("Store visit");
  await wait("chance of a store visit");
  await click("What-if lab");
  await click("Pickup with 30% off");
  await click("Compare predictions");
  await page
    .getByRole("button", { name: "Save simulation" })
    .and(page.locator(":enabled"))
    .waitFor();
  await snap("whatif");
  await click("Save simulation");
  await page.waitForFunction(() =>
    document.body.textContent.includes("Change the stock"),
  );
  await click("Restore original");
  await page
    .waitForResponse((r) => r.url().endsWith("/predict"), { timeout: 3000 })
    .catch(() => {});
  await click("Stores & offers");
  await wait("preferred");
  await click("Eligible offers");
  await click("Model results");
  await wait("Confusion matrix");
  await page
    .locator("td")
    .getByText("Matched GRU", { exact: true })
    .first()
    .waitFor({ timeout: 8000 });
  await wait("Current Transformer");
  await click("Purchase");
  await page.getByLabel("Reference model").selectOption("full");
  await wait("Does a longer history help?");
  await page.getByLabel("Reference model").selectOption("v6_gru");
  await wait("Compared with Matched GRU");
  await click("Simulated channels");
  await wait("interval for the change in switch F1");
  await wait("Switch F1");
  await click("Observed actions");
  await page.getByLabel("Reference model").selectOption("v4");
  await wait("Did we meet both goals?");
  await snap("results");
  await click("Switches");
  await wait("By direction");
  await click("Maximum F1");
  await click("Balanced accuracy");
  await snap("switches");
  for (const [tab, txt] of [
    ["Ablations", "Which features made a difference?"],
    ["Switches", "Simulated channel changes"],
    ["Training", "Training history"],
    ["Calibration", "Reliability"],
  ]) {
    await click(tab);
    await wait(txt);
  }
  await click("Cart review");
  await wait("951,223");
  await wait("Which actions get confused?");
  await snap("december");
  await click("November");
  await wait("30,170");
  await page.getByLabel("Inspect errors for").selectOption("2");
  await click("Standard");
  await wait("False positives");
  await page.getByRole("button", { name: "Explain score" }).nth(1).click();
  await wait("Why this cart score?");
  await wait("Spend");
  await click("See what happened");
  await wait("This was a false cart alert");
  await snap("explain");
  await click("Model results");
  await click("Calibration");
  await wait("Reliability");
  await click("Change theme");
  await snap("calibration");
  assert((await page.locator(".recharts-line-curve").count()) === 2);
  assert((await page.locator(".recharts-line-dot").count()) >= 10);
  await page.setViewportSize({ width: 390, height: 844 });
  await click("Overview");
  await wait("Shopping activity");
  await snap("mobile");
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await click("Model results");
  await page
    .locator("td")
    .getByText("Matched GRU", { exact: true })
    .first()
    .waitFor({ timeout: 8000 });
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await click("Cart review");
  await wait("951,223");
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await snap("review-mobile");
  await page.goto("http://127.0.0.1:8765/presentation.html");
  await page.keyboard.press("ArrowRight");
  await wait("What can a November");
  console.log({ key, model: pred.model, action: pred.action, errors });
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
