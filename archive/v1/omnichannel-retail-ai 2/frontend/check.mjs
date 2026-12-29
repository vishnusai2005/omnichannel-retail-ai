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
  await click("Event patterns");
  await wait("Leading categories");
  await click("Journeys");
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
  await click("A · Observed");
  await wait("Next action");
  await click("Explanations");
  await wait("Integration residual");
  await click("What-if lab");
  await click("Compare predictions");
  await wait("Absolute change");
  await click("Save simulation");
  await page.waitForFunction(()=>!document.body.textContent.includes("Absolute change"));
  await click("Restore original");
  await click("Retail context");
  await wait("preferred");
  await click("Eligible offers");
  await click("Model results");
  await wait("Confusion matrix");
  for (const [tab, txt] of [
    ["Ablations", "Feature removal"],
    ["Switches", "Simulated channel changes"],
    ["Training", "Training history"],
    ["Calibration", "Reliability"],
  ]) {
    await click(tab);
    await wait(txt);
  }
  await click("Change theme");
  await snap("calibration");
  assert((await page.locator(".recharts-line-curve").count())===2);
  assert((await page.locator(".recharts-line-dot").count())>=10);
  await page.setViewportSize({ width: 390, height: 844 });
  await click("Overview");
  await wait("Interaction volume");
  await snap("mobile");
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  console.log({ key, action: pred.action, errors });
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
