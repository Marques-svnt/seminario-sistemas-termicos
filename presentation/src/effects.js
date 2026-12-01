/**
 * Presentation polish: staggered entrances, KPI count-up and cover heat-flow particles.
 * Everything is skipped in print view (?print-pdf) and under prefers-reduced-motion.
 */

const STAGGER_SELECTOR = [
  '.card',
  '.kpi-card',
  '.svg-panel',
  '.chip',
  '.eq-box',
  '.media-stage',
  '.chart-box',
  '.presenter-card',
  '.cover-hero > *',
].join(',');

const NUM_RE = /^(\D*?)(-?[\d.]*\d(?:,\d+)?)(.*)$/s;

/**
 * Animates static KPI numbers of a slide from 0 to their final text.
 * Widgets (live sliders) and values containing markup are left alone.
 * @param {HTMLElement | undefined} slide - Slide that just became current.
 */
function countUp(slide) {
  slide?.querySelectorAll('.kpi-value').forEach((el) => {
    if (el.closest('[id^="widget-"]') || el.children.length) return;
    const target = el.dataset.fxTarget ?? el.textContent;
    el.dataset.fxTarget = target;
    const m = target.match(NUM_RE);
    if (!m) return;
    const decimals = (m[2].split(',')[1] ?? '').length;
    const value = Number.parseFloat(m[2].replace(/\./g, '').replace(',', '.'));
    if (!Number.isFinite(value)) return;
    const t0 = performance.now();
    const fmt = (v) =>
      v.toLocaleString('pt-BR', {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
        useGrouping: false,
      });
    const step = (now) => {
      const p = Math.min((now - t0) / 900, 1);
      el.textContent = p < 1 ? m[1] + fmt(value * (1 - (1 - p) ** 3)) + m[3] : target;
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

/**
 * Cover background: particles drift left -> right, shifting from cold (sky) to hot
 * (orange) as they cross, a nod to heat pumped from the cold to the hot reservoir.
 * @param {import('reveal.js').Api} deck - Reveal instance.
 */
function initCoverParticles(deck) {
  const cover = document.getElementById('slide-01');
  if (!cover) return;
  const canvas = document.createElement('canvas');
  canvas.className = 'fx-particles';
  canvas.setAttribute('aria-hidden', 'true');
  cover.prepend(canvas);
  const W = 1280;
  const H = 720;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  const parts = Array.from({ length: 90 }, () => ({
    x: Math.random() * W,
    y: Math.random() * H,
    r: 0.8 + Math.random() * 1.8,
    v: 0.25 + Math.random() * 0.6,
    phase: Math.random() * Math.PI * 2,
  }));
  const cold = [56, 189, 248];
  const hot = [251, 146, 60];
  let running = false;

  const frame = (t) => {
    if (!running) return;
    ctx.clearRect(0, 0, W, H);
    for (const p of parts) {
      p.x += p.v;
      if (p.x > W + 10) {
        p.x = -10;
        p.y = Math.random() * H;
      }
      const y = p.y + Math.sin(t / 1400 + p.phase) * 10;
      const u = Math.min(Math.max(p.x / W, 0), 1);
      const c = cold.map((a, i) => Math.round(a + (hot[i] - a) * u));
      ctx.beginPath();
      ctx.arc(p.x, y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${c.join(',')},${0.18 + 0.32 * Math.sin(Math.PI * u)})`;
      ctx.fill();
    }
    requestAnimationFrame(frame);
  };
  const sync = () => {
    const shouldRun = deck.getCurrentSlide() === cover && !document.hidden;
    if (shouldRun && !running) {
      running = true;
      requestAnimationFrame(frame);
    }
    running = shouldRun;
  };
  deck.on('slidechanged', sync);
  document.addEventListener('visibilitychange', sync);
  sync();
}

/**
 * Enables all presentation effects once Reveal is ready.
 * @param {import('reveal.js').Api} deck - Initialized Reveal instance.
 */
export function initEffects(deck) {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (deck.isPrintView() || reduced) return;
  document.documentElement.classList.add('fx');
  deck.getSlides().forEach((slide) => {
    slide.querySelectorAll(STAGGER_SELECTOR).forEach((el, i) => {
      el.style.setProperty('--fx-i', String(Math.min(i, 14)));
    });
  });
  deck.on('slidechanged', ({ currentSlide }) => countUp(currentSlide));
  countUp(deck.getCurrentSlide());
  initCoverParticles(deck);
}
