import Reveal from 'reveal.js';
import 'reveal.js/dist/reveal.css';
import katex from 'katex';
import 'katex/dist/katex.min.css';

import '@fontsource/plus-jakarta-sans/400.css';
import '@fontsource/plus-jakarta-sans/500.css';
import '@fontsource/plus-jakarta-sans/600.css';
import '@fontsource/plus-jakarta-sans/700.css';
import '@fontsource/plus-jakarta-sans/800.css';
import '@fontsource/jetbrains-mono/400.css';
import '@fontsource/jetbrains-mono/600.css';
import '@fontsource/jetbrains-mono/700.css';
import '@fontsource/jetbrains-mono/800.css';

import './styles/tokens.css';
import {
  renderIdealCycleDiagrams,
  hydrateSlideMetrics,
  initMediaViewer,
  renderSlide16QrCode,
} from './slides/hydrateData.js';
import { initCycleToggle } from './widgets/CycleToggle.js';
import { initCopCalculator } from './widgets/CopCalculator.js';
import { initValidationCharts } from './widgets/ValidationCharts.js';
import { initEffects } from './effects.js';

/**
 * Render all KaTeX expressions marked with [data-katex] synchronously.
 */
function renderAllKatex() {
  document.querySelectorAll('[data-katex]').forEach((el) => {
    const tex = el.getAttribute('data-katex');
    if (!tex) return;
    katex.render(tex, el, {
      throwOnError: false,
      displayMode: false,
    });
  });
}

/**
 * Fetch offline JSON data contracts via relative paths compatible with Vite base './'.
 * @param {string} relPath - Relative URL under public/.
 * @returns {Promise<object|null>} Parsed JSON payload.
 */
async function fetchJson(relPath) {
  try {
    const resp = await fetch(relPath);
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  }
}

async function bootstrap() {
  renderAllKatex();
  initMediaViewer();
  await renderSlide16QrCode();

  const [cycleData, cfdData, residualsData] = await Promise.all([
    fetchJson('./data/cycle_0d.json'),
    fetchJson('./data/cfd_validation.json'),
    fetchJson('./data/residuals.json'),
  ]);

  if (cycleData) {
    renderIdealCycleDiagrams(cycleData);
  }
  if (cycleData || cfdData) {
    hydrateSlideMetrics(cycleData, cfdData);
  }

  initCycleToggle(document.getElementById('widget-cycle-toggle'));
  initCopCalculator(document.getElementById('widget-cop-calculator'), cycleData);
  initValidationCharts(
    document.getElementById('widget-validation-charts'),
    cfdData,
    residualsData,
  );

  const deck = new Reveal({
    width: 1280,
    height: 720,
    margin: 0.02,
    minScale: 0.2,
    maxScale: 2.0,
    hash: true,
    slideNumber: 'c/t',
    controls: true,
    progress: true,
    center: false,
    transition: 'fade',
    pdfSeparateFragments: false,
  });

  await deck.initialize();
  initEffects(deck);

  // Trigger window resize on slide change so Chart.js canvases inside hidden slides snap cleanly
  deck.on('slidechanged', () => {
    window.dispatchEvent(new Event('resize'));
  });
}

bootstrap();
