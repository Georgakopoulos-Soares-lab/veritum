// Render an HTML figure (content in .wrap) to a 300 dpi PNG at a fixed print width and a PDF.
// Usage: node render_html_fig.js in.html out_stem [width_in]
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const [src, outStem, widthArg] = process.argv.slice(2);
const WIDTH_IN = parseFloat(widthArg || '7.2');
(async () => {
  const b = await chromium.launch();
  let p = await b.newPage({ viewport: { width: 1200, height: 900 } });
  await p.goto('file://' + path.resolve(src));
  const box = await p.locator('.wrap').boundingBox();
  const scale = (WIDTH_IN * 300) / box.width;
  await p.close();
  p = await b.newPage({ viewport: { width: Math.ceil(box.width), height: 900 }, deviceScaleFactor: scale });
  await p.goto('file://' + path.resolve(src));
  await p.locator('.wrap').screenshot({ path: outStem + '.raw.png' });
  const hIn = (box.height / box.width) * WIDTH_IN;
  await p.addStyleTag({ content: `@page{margin:0} html,body{margin:0}` });
  await p.pdf({ path: outStem + '.pdf', width: `${WIDTH_IN}in`, height: `${(hIn + 0.02).toFixed(3)}in`, scale: (WIDTH_IN * 96) / box.width, printBackground: true, pageRanges: '1' });
  await b.close();
  console.log(JSON.stringify({ cssWidth: box.width, widthIn: WIDTH_IN, heightIn: +hIn.toFixed(2) }));
})();
