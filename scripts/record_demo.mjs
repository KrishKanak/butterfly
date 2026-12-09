// Records the 45-second demo video from the built replay site (SPEC §15 storyboard) as MP4.
//
//   cd web && npm run build && npm run preview          # serves the site on 127.0.0.1:4173
//   node scripts/record_demo.mjs --out results/demo      # from the repo root; needs ffmpeg
//
// Every number on screen is the site's own text (checked by the numbers-match tests); captions are
// narration and carry no numbers. The world is drought seed 1005, the median D - C world of its
// family by the exporter's fixed selection rule (not chosen by hand).
import { execFileSync } from 'node:child_process';
import { mkdirSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const require = createRequire(new URL('../web/package.json', import.meta.url));
const { chromium } = require('playwright');

const { values: args } = parseArgs({
  options: {
    out: { type: 'string', default: 'results/demo' },
    base: { type: 'string', default: 'http://127.0.0.1:4173/' },
    seconds: { type: 'string', default: '45' },
  },
});
const out = resolve(args.out);
const raw = join(out, 'raw');
rmSync(raw, { recursive: true, force: true });
mkdirSync(raw, { recursive: true });
const BASE = args.base;
const EP = 'drought-1005-D';
const W = 1280, H = 720;

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: W, height: H }, recordVideo: { dir: raw, size: { width: W, height: H } }, deviceScaleFactor: 1 });
const t0 = Date.now();
const p = await ctx.newPage();
const errors = [];
p.on('pageerror', (e) => errors.push(String(e)));
p.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });

await p.addInitScript(() => {
  const css = `
    #demo-cap{position:fixed;left:0;right:0;bottom:0;z-index:99999;background:rgba(17,17,17,.88);color:#fff;
      font:600 26px/1.3 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:18px 40px 20px;text-align:center;
      transition:opacity .25s}
    #demo-cap #demo-tag{display:block;font:400 15px/1.3 -apple-system,BlinkMacSystemFont,sans-serif;color:#bbb;margin-top:4px}
    #demo-card{position:fixed;inset:0;z-index:100000;background:#111;color:#fff;display:none;flex-direction:column;
      align-items:center;justify-content:center;font:600 34px/1.4 -apple-system,BlinkMacSystemFont,sans-serif;text-align:center;gap:18px}
    #demo-curtain{position:fixed;inset:0;z-index:99998;background:#f9f9f9;opacity:0;pointer-events:none;transition:opacity .18s}
    #demo-card small{font-weight:400;font-size:24px;color:#ccc}
    html{scroll-behavior:smooth}`;
  addEventListener('DOMContentLoaded', () => {
    const s = document.createElement('style'); s.textContent = css; document.head.append(s);
    for (const id of ['demo-cap', 'demo-card', 'demo-curtain']) { const d = document.createElement('div'); d.id = id; document.body.append(d); }
    document.getElementById('demo-cap').innerHTML = '<span id="demo-main"></span><span id="demo-tag"></span>';
  });
});

const cap = (t) => p.evaluate((t) => { document.getElementById('demo-main').textContent = t; document.getElementById('demo-cap').style.opacity = t ? '1' : '0'; }, t);
const tag = (t) => p.evaluate((t) => { const c = document.getElementById('demo-tag'); c.textContent = t; c.style.display = t ? 'block' : 'none'; }, t);
const go = async (hash) => { await p.evaluate((h) => { location.hash = h; }, hash); await p.waitForTimeout(120); };
const scrollToEl = async (sel, offset = 70) => p.locator(sel).first().evaluate((e, o) => window.scrollTo({ top: e.getBoundingClientRect().top + scrollY - o, behavior: 'smooth' }), offset);
const wait = (ms) => p.waitForTimeout(ms);
const curtain = (on) => p.evaluate((on) => { document.getElementById('demo-curtain').style.opacity = on ? '1' : '0'; }, on);
// A page change behind a curtain: navigate, wait until the target is rendered, jump to it, reveal.
const cut = async (hash, sel, offset) => {
  await curtain(true); await wait(200);
  await p.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
  await go(hash);
  await p.locator(sel).first().waitFor();
  await wait(150);
  await p.locator(sel).first().evaluate((e, o) => window.scrollTo({ top: e.getBoundingClientRect().top + scrollY - o, behavior: 'instant' }), offset);
  await wait(100);
  await curtain(false);
};

// Load once (not part of the video: trimmed below).
await p.goto(BASE + '#city/' + EP + '/0');
await p.locator('svg').first().waitFor();
await p.evaluate(() => window.scrollTo({ top: 195, behavior: 'instant' }));
await wait(800);
const start = (Date.now() - t0) / 1000;
const marks = [];
const mark = (name) => marks.push([name, ((Date.now() - t0) / 1000 - start).toFixed(2)]);

// 0-5 s: the reservoir falls; the low-storage alarm on day 30.
mark('city');
await tag('Real replay · drought world, test seed 1005 (median D − C) · D: LLM with simulation');
await cap('A drought. The reservoir keeps falling.');
for (let d = 1; d <= 29; d++) { await go(`#city/${EP}/${d}`); if (d === 25) await cap('Storage falls below the low-storage alarm: time to decide.'); }
await wait(900);

// 5-10 s: the LLM proposes plans and calls the simulator.
mark('console');
await cap('The LLM proposes candidate plans and calls the simulator.');
await cut(`#console/${EP}`, 'h2:has-text("Day 30")', 20);
await wait(3700);

// 10-14 s: the world branches.
mark('tree');
await cap('Each plan runs in an isolated branch, across the same sampled futures.');
await cut(`#timeline/${EP}/30/30`, 'h2:has-text("Decisions")', 90);
await wait(3100);

// 14-24 s: candidate futures with uncertainty bands.
mark('fans');
await scrollToEl('h2:has-text("Decision on day 30")', 10);
await cap("Simulated futures with uncertainty bands, on the agent's own, imperfect model of the world.");
await wait(4800);
await cap('Blue: what the agent expected for each plan. The bold panel is the plan it chose.');
await wait(5500);

// 24-33 s: commit, then what actually happened.
mark('actual');
await scrollToEl('h2:has-text("Decision on day 30")', -330);
await cap('It commits the chosen plan. Black: what actually happened, including its later decisions.');
for (let d = 30; d <= 89; d += 2) { await go(`#timeline/${EP}/30/${d}`); }
await go(`#timeline/${EP}/30/89`);
await wait(2500);

// 33-42 s: measured results vs baselines.
mark('results');
await tag('');
await cap('Across held-out worlds, against plain search with the same budget: no difference detected.');
await cut('#results', '#primary-h', 20);
await wait(3200);
mark('secondary');
await scrollToEl('#sec-h', 20);
await cap('Against the same LLM without simulation, it did much better (secondary result).');
await wait(3300);
mark('confirm');
await scrollToEl('#confirm-h', 20);
await cap('And a fixed rule beat both on demand surges (pre-registered tests).');
await wait(2600);

// 42-45 s: end card.
mark('card');
await cap('');
await p.evaluate(() => {
  const c = document.getElementById('demo-card');
  c.innerHTML = 'BUTTERFLY<small>Does simulating futures help an LLM agent?<br>Code and report: github.com/KrishKanak/butterfly<br>Replay site: krishkanak.github.io/butterfly</small>';
  c.style.display = 'flex';
});
await wait(4200);
mark('end');

await p.close();
await ctx.close(); await browser.close();
if (errors.length) throw new Error(`page errors while recording: ${errors.join('; ')}`);

// Trim the page load and encode H.264 (yuv420p plays everywhere; faststart for the web).
const webm = join(raw, readdirSync(raw).find((f) => f.endsWith('.webm')));
const mp4 = join(out, 'butterfly-demo.mp4');
execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-ss', start.toFixed(3), '-i', webm, '-t', args.seconds,
  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'slow', '-movflags', '+faststart', '-an', mp4]);
writeFileSync(join(out, 'timing.json'), JSON.stringify({ mp4, start, marks }, null, 1));
console.log(JSON.stringify({ mp4, marks }));
