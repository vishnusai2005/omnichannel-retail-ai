import { chromium } from "playwright";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";
const chrome=await chromium.launch({channel:"chrome"});
const url=pathToFileURL(path.resolve("docs/transformer-v3.html")).href;
const d=JSON.parse(readFileSync("reports/transformer_v3.json","utf8"));
try {
  for (const width of [1360,390]) {
    const page=await chrome.newPage({viewport:{width,height:920}});
    const errs=[];
    page.on("pageerror",e=>errs.push(e.message));
    await page.goto(url);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    const numbers=await page.locator(".kpis b").allInnerTexts();
    assert.deepEqual(numbers,["accuracy","f1","precision","recall"].map(k=>(100*d.test[k]).toFixed(2)+"%"));
    const button=page.getByText("Show row percentages");
    await button.click();
    assert.ok((await page.locator("#matrix tbody").innerText()).includes("%"));
    await page.getByText("Show counts").click();
    for (const [title,file] of [["Results CSV","transformer_v3.csv"],["Training CSV","v3_training.csv"]]) {
      const [download]=await Promise.all([page.waitForEvent("download"),page.getByRole("button",{name:title,exact:true}).click()]);
      assert.ok(readFileSync(await download.path()).equals(readFileSync("reports/"+file)));
    }
    await page.emulateMedia({media:"print"});
    const layout=await page.evaluate(()=>[...document.querySelectorAll("section")].map(sec=>{
      const before=sec.querySelector("footer").getBoundingClientRect().top;
      const last=Math.max(...[...sec.children].filter(e=>e.tagName!=="FOOTER").map(e=>e.getBoundingClientRect().bottom));
      return [Math.round(before-last),sec.scrollWidth-sec.clientWidth]
    }));
    console.log(width,layout);
    assert.ok(layout.every(([gap,over])=>gap>=8&&over===0));
    assert.deepEqual(errs,[]);
    await page.close();
  }
} finally {await chrome.close()}
