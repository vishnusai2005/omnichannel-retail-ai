import { chromium } from "playwright";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

const browser=await chromium.launch({channel:"chrome"});
const file=path.resolve("docs/hybrid-study.html");
const data=JSON.parse(readFileSync("reports/hybrid.json","utf8"));
const pct=n=>n===null?"—":(100*n).toFixed(n>0 && n<.01?4:2)+"%";
try {
  for(const copy of ["frontend/public","frontend/dist"]) assert.ok(readFileSync(file).equals(readFileSync(copy+"/hybrid-study.html")));
  for (const width of [1360,390]) {
    const page=await browser.newPage({viewport:{width,height:920}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.goto(pathToFileURL(file).href);
    assert.equal(await page.locator("#system").inputValue(),data.selected);
    assert.equal(await page.locator("#page-3 tbody tr").count(),24);
    for(const [name,model] of Object.entries(data.models)){
      await page.selectOption("#system",name);
      for (const r of [{...model,coverage:1},...data.curves[name]]){
        await page.selectOption("#threshold",r.threshold?.toFixed(2)||"all");
        const displayed=await page.locator(".kpis b").allInnerTexts();
        assert.deepEqual(displayed,["coverage","accuracy","f1","cart_recall"].map(k=>pct(r[k])));
        const bars=await page.locator("#bars li span:last-child").allInnerTexts();
        assert.deepEqual(bars,r.support.map((n,i)=>n.toLocaleString("en-US")+" of "+model.support[i].toLocaleString("en-US")+" · "+pct(n/model.support[i])));
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
      }
    }
    for (const [title,key] of [["Results CSV","hybrid"],["Coverage CSV","hybrid_coverage"]]) {
      const [download]=await Promise.all([page.waitForEvent("download"),page.getByRole("button",{name:title,exact:true}).click()]);
      assert.ok(readFileSync(await download.path()).equals(readFileSync("reports/"+key+".csv")));
    }
    await page.selectOption("#system",data.selected);
    await page.selectOption("#threshold","0.70");
    await page.locator("#explore").screenshot({path:"../../work/hybrid-"+width+".png"});
    await page.emulateMedia({media:"print"});
    const layout=await page.evaluate(()=>[...document.querySelectorAll("section")].map(sec=>{
      const before=sec.querySelector("footer").getBoundingClientRect().top;
      const last=Math.max(...[...sec.children].filter(e=>e.tagName!=="FOOTER").map(e=>e.getBoundingClientRect().bottom));
      return [Math.round(before-last),sec.scrollWidth-sec.clientWidth]
    }));
    console.log(width,layout);
    assert.ok(layout.length===5&&layout.every(([gap,over])=>gap>=8&&over===0));
    assert.deepEqual(errors,[]);
    await page.close();
  }
} finally {await browser.close()}
