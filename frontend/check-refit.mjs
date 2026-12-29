import { chromium } from "playwright";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const browser = await chromium.launch({ channel: "chrome" });
const data = JSON.parse(readFileSync("../reports/refit.json", "utf8"));
const base = "http://127.0.0.1:8765/";
try {
  for (const width of [1360, 390]) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(base);
    const click = async (name) =>
      page
        .getByRole("button", { name, exact: true })
        .first()
        .click({ timeout: 6000 });
    await click("Model results");
    await click("Retraining");
    assert.equal(
      await page.locator("header a").getAttribute("href"),
      "/export/refit",
    );
    for (const [window, d] of Object.entries(data)) {
      await click(window);
      const text = await page.locator("main").innerText();
      for (const k of ["accuracy", "macro", "cart"])
        assert.ok(
          text.includes((d.models.Transformer[k] * 100).toFixed(2) + "%"),
        );
      assert.ok(text.includes("false cart alerts"));
      if (window === "Dec 13–14") {
        assert.ok(text.includes("12,602 fewer") && text.includes("128 fewer"));
        await page.screenshot({
          path: "../../../work/refit-" + width + ".png",
          fullPage: true,
        });
      }
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
    }
    for (const [url, file] of [
      ["export/refit", "reports/refit.csv"],
      ["study/updated", "docs/updated.pdf"],
    ]) {
      const r = await page.request.get(base + url);
      assert.ok(r.ok() && (await r.body()).equals(readFileSync("../" + file)));
    }
    await page.goto(base + "#retraining");
    await page.reload();
    await page
      .getByText("Did both scores reach 90%?")
      .waitFor({ timeout: 8000 });
    assert.deepEqual(errors, []);
    console.log("Verified all three windows and downloads at", width);
    await page.close();
  }
} finally {
  await browser.close();
}
