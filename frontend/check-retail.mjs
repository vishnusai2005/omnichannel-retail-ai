import { chromium } from "playwright";
import assert from "node:assert/strict";
import { readFileSync, mkdirSync } from "node:fs";
const browser = await chromium.launch({ channel: "chrome" });
const data = JSON.parse(readFileSync("../reports/retail.json", "utf8"));
const base = "http://127.0.0.1:8765/";
const pct = (x) => (100 * x).toFixed(2) + "%";
mkdirSync("../.local/retail", {recursive:true});
try {
  for (const width of [1360, 390]) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(base + "#stores");
    await page.getByText("What was known at forecast time?").waitFor({ timeout: 10000 });
    const links = await page.locator("aside > a").evaluateAll(els => els.map(e => e.getBoundingClientRect().toJSON()));
    assert.ok(links[0].right <= links[1].left || links[0].bottom <= links[1].top);
    assert.equal(await page.locator("header a").getAttribute("href"), "/export/retail");
    assert.equal(await page.getByText("Study report", { exact: true }).getAttribute("href"), "/study/retail");
    for (const [key, label] of [["ga4","Google Merchandise Store"],["cosmetics","Cosmetics store"]]){
      await page.getByRole("button",{name:label}).click();
      const m = data[key].models.Context;
      const text = await page.locator("main").innerText();
      for (const v of [m.accuracy,m.macro,m.cart,m.classes[2].f1]) assert.ok(text.includes(pct(v)));
      assert.ok(text.includes(key === "ga4" ? "shipping or payment" : "earlier removal"));
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.screenshot({ path: "../.local/retail/" + key + width + ".png",fullPage: true });
      const t = page.locator("main table").first();
      assert.equal(await t.locator("tbody tr").count(),7);
      for (const raw of [false,true]){
        if(raw) await page.getByRole("button",{name:"Show raw scores"}).click();
        for(const [i,name] of ["Context","Core","GRU","Order","Majority","Markov","Logistic"].entries()){
          const models = data[key].models;
          const s = raw ? (models[name+" raw"] ?? models[name]) : models[name];
          const row = await t.locator("tbody tr").nth(i).innerText();
          for(const v of [s.accuracy,s.macro,s.cart,s.classes[2].f1]) assert.ok(row.includes(pct(v)),name);
        }
      }
      await page.getByRole("button",{name:"Show adjusted scores"}).click();
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    for (const [url, file] of [["export/retail","reports/retail.csv"],["study/retail","docs/retail.pdf"]]) {
      const r = await page.request.get(base + url);
      assert.ok(r.ok() && (await r.body()).equals(readFileSync("../" + file)));
    }
    assert.deepEqual(errors, []);
    console.log("Verified both stores, raw and adjusted scores, table layout and downloads at", width);
    await page.close();
  }
} finally {
  await browser.close();
}
