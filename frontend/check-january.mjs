import { chromium } from "playwright";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const browser = await chromium.launch({ channel: "chrome" });
const data = JSON.parse(readFileSync("../reports/history.json", "utf8"));
const base = "http://127.0.0.1:8765/";
try {
  for (const width of [1360, 390]) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(base + "#january");
    await page
      .getByText("Which outcomes were missed?")
      .waitFor({ timeout: 15000 });
    assert.equal(
      await page.locator("header a").getAttribute("href"),
      "/export/history",
    );
    assert.ok(
      (await page.locator("header").innerText()).includes("January 2020"),
    );
    for (const k of ["accuracy", "macro", "cart"])
      assert.ok(
        (await page.locator("main").innerText()).includes(
          (data.models.Expanded[k] * 100).toFixed(2) + "%",
        ),
      );
    assert.ok(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await page.screenshot({
      path: "../../../work/january-" + width + ".png",
      fullPage: true,
    });
    await page
      .getByLabel("January reference")
      .selectOption("Previous Transformer");
    await page.getByText("Show all 22 comparisons").click();
    assert.equal(
      await page.locator("main table").first().locator("tbody tr").count(),
      22,
    );
    for (const [url, file] of [
      ["export/history", "reports/history.csv"],
      ["study/january", "docs/january.pdf"],
      ["export/signals", "docs/history/retail_signals.csv"],
    ]) {
      const r = await page.request.get(base + url);
      assert.ok(r.ok() && (await r.body()).equals(readFileSync("../" + file)));
    }
    assert.deepEqual(errors, []);
    console.log("Verified January study and downloads at", width);
    await page.close();
  }
} finally {
  await browser.close();
}
