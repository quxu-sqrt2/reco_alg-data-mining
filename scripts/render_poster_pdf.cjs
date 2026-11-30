const path = require("path");
const { pathToFileURL } = require("url");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "..");
const out = path.join(root, "output", "pdf");
const edge = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";

async function render(name, htmlName, width, height) {
  const browser = await chromium.launch({ executablePath: edge, headless: true });
  const page = await browser.newPage();
  await page.goto(pathToFileURL(path.join(out, htmlName)).href, { waitUntil: "load" });
  await page.emulateMedia({ media: "print" });
  await page.pdf({
    path: path.join(out, name),
    width,
    height,
    landscape: false,
    printBackground: true,
    preferCSSPageSize: false,
    margin: { top: "0mm", right: "0mm", bottom: "0mm", left: "0mm" },
    displayHeaderFooter: false,
    tagged: true,
  });
  await browser.close();
}

(async () => {
  const outputTag = process.env.POSTER_OUTPUT_TAG || "final";
  if (process.env.POSTER_LAYOUT === "team") {
    await render(
      `ai3602_goodreads_poster_en_a1_${outputTag}.pdf`,
      "poster_en_a1_team_layout_print.html",
      "841mm",
      "594mm"
    );
    return;
  }
  for (const lang of ["en", "zh"]) {
    await render(`ai3602_goodreads_poster_${lang}_a1_${outputTag}.pdf`, `poster_${lang}_a1_final_print.html`, "841mm", "594mm");
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
