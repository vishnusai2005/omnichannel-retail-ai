import { chromium } from "playwright";
import path from "node:path";
import { pathToFileURL } from "node:url";
const b = await chromium.launch({ channel: "chrome" });
for (let file of process.argv.length > 2
  ? process.argv.slice(2)
  : ["report", "paper", "presentation"]) {
  const p = await b.newPage({
    viewport:
      file === "presentation"
        ? { width: 1280, height: 720 }
        : { width: 794, height: 1122 },
  });
  await p.goto(pathToFileURL(path.resolve("docs/" + file + ".html")).href);
  await p.emulateMedia({ media: "print" });
  await p.evaluate(() => document.fonts.ready);
  const res = await p.evaluate(() =>
    Array.from(document.querySelectorAll("section")).map((s) => {
      let f = s.querySelector("footer").getBoundingClientRect(),
        end = Math.max(
          ...Array.from(s.children)
            .filter((c) => !["FOOTER", "ASIDE"].includes(c.tagName))
            .map((c) => c.getBoundingClientRect().bottom),
        );
      return [Math.round(f.top - end), s.scrollWidth - s.clientWidth];
    }),
  );
  console.log(file, res);
  if (
    ["updated", "january", "retail"].includes(file) &&
    res.some(([gap, overflow]) => gap < 0 || overflow > 0)
  )
    throw Error("Report overflow");
  await p.pdf({
    path: "docs/" + file + ".pdf",
    preferCSSPageSize: true,
    printBackground: true,
  });
  await p.close();
}
await b.close();
