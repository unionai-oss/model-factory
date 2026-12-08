// Render frames of one cut deterministically with headless Chromium.
//   node render.js 60                 -> ../out/frames/60/f_00000.jpg ...
//   node render.js 30 --stills 1,7.5  -> ../out/stills/30/t_001.00.png ...
//   options: --workers N (default 4), --from F --to F (frame range)
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const os = require('os');

function findChrome() {
  if (process.env.CHROME) return process.env.CHROME;
  const base = path.join(os.homedir(), 'Library/Caches/ms-playwright');
  const dirs = fs.readdirSync(base).filter((d) => d.startsWith('chromium_headless_shell-')).sort().reverse();
  for (const d of dirs) for (const sub of fs.readdirSync(path.join(base, d))) {
    const exe = path.join(base, d, sub, 'headless_shell');
    if (fs.existsSync(exe)) return exe;
  }
  throw new Error('no headless_shell found; set CHROME');
}

async function main() {
  const args = process.argv.slice(2);
  const cut = args[0];
  const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
  const workers = +opt('--workers', 4);
  const stills = opt('--stills', null);
  const root = path.resolve(__dirname, '..', 'out');
  const browser = await chromium.launch({ executablePath: findChrome(), args: ['--force-color-profile=srgb', '--allow-file-access-from-files', '--hide-scrollbars'] });
  const url = 'file://' + path.join(__dirname, 'scene.html');

  async function newPage() {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
    page.on('pageerror', (e) => { console.error('pageerror', e); process.exitCode = 1; });
    await page.goto(url);
    await page.evaluate(() => document.fonts.ready);
    const info = await page.evaluate((c) => window.setup(c), cut);
    return { page, info };
  }

  if (stills) {
    const dir = path.join(root, 'stills', cut);
    fs.mkdirSync(dir, { recursive: true });
    const { page } = await newPage();
    for (const s of stills.split(',').map(Number)) {
      await page.evaluate((t) => window.renderFrame(t), s);
      await page.screenshot({ path: path.join(dir, `t_${s.toFixed(2).padStart(6, '0')}.png`) });
    }
    await browser.close();
    return;
  }

  const dir = path.join(root, 'frames', cut);
  fs.mkdirSync(dir, { recursive: true });
  const probe = await newPage();
  const total = probe.info.frames, fps = probe.info.fps;
  await probe.page.close();
  const from = +opt('--from', 0), to = +opt('--to', total);
  const n = to - from, chunk = Math.ceil(n / workers);
  const t0 = Date.now();
  let done = 0;
  await Promise.all([...Array(workers)].map(async (_, w) => {
    const a = from + w * chunk, b = Math.min(to, a + chunk);
    if (a >= b) return;
    const { page } = await newPage();
    for (let f = a; f < b; f++) {
      await page.evaluate((t) => window.renderFrame(t), f / fps);
      await page.screenshot({ path: path.join(dir, `f_${String(f).padStart(5, '0')}.jpg`), type: 'jpeg', quality: 93 });
      if (++done % 150 === 0) console.log(`${cut}: ${done}/${n} frames, ${((Date.now() - t0) / done).toFixed(0)} ms/frame`);
    }
    await page.close();
  }));
  console.log(`${cut}: ${n} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  await browser.close();
}
main().catch((e) => { console.error(e); process.exit(1); });
