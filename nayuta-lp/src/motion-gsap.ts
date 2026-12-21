// GSAP + ScrollTrigger による Nayuta LP のモーション層
//
// - prefers-reduced-motion / data-motion="off" では一切動かさない
// - HeadlessChrome（スクリーンショット撮影）かつ data-motion!="live" では初期 opacity:0 隠蔽を行わない
// - ヒーローの登場演出は /assets/motion/motion.js が担当し、本モジュールはスクロール連動・
//   デスクトップ版ヒーローの実演タイピング・文脈変換デモ・数値カウントアップ・カード内演出を担当する
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

gsap.registerPlugin(ScrollTrigger);

interface DesktopHeroFrame {
  before: string;
  selected: string;
  after: string;
  active: number;
  open: boolean;
  hold?: number;
}

interface ConvertCandidate {
  key: string;
  word: string;
  basePct: number;
  ctxPct: number;
  win?: boolean;
}

interface ConvertCase {
  id: string;
  reading: string;
  winner: string;
  before: string;
  after: string;
  clues: string[];
  candidates: ConvertCandidate[];
}

declare global {
  interface Window {
    __NAYUTA_HERO_FRAMES__?: Record<string, DesktopHeroFrame[]>;
    __NAYUTA_CONVERT_CASES__?: ConvertCase[];
  }
}

const PAUSE_SVG =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4.6" y="3.4" width="2.4" height="9.2" rx="1" fill="currentColor"/><rect x="9" y="3.4" width="2.4" height="9.2" rx="1" fill="currentColor"/></svg>';
const PLAY_SVG =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5.6 3.4l7 4.6-7 4.6z" fill="currentColor"/></svg>';

function shouldAnimate(): boolean {
  const html = document.documentElement;
  if (html.dataset.motion === 'off') return false;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
  return true;
}

function isHeadlessShot(): boolean {
  return (
    /HeadlessChrome/.test(navigator.userAgent) &&
    document.documentElement.dataset.motion !== 'live'
  );
}

/** ヒーロー窓のスクロール追従（わずかな奥行き感） */
function initHeroParallax(): void {
  const hero = document.querySelector<HTMLElement>('.hero--centred');
  const kb = hero?.querySelector<HTMLElement>('.hero__window > .kb');
  if (!hero || !kb || isHeadlessShot()) return;

  gsap.to(kb, {
    y: -26,
    scale: 0.985,
    ease: 'none',
    scrollTrigger: {
      trigger: hero,
      start: 'top top',
      end: 'bottom top',
      scrub: 0.6,
    },
  });
}

/** Linux / Windows ヒーロー窓の GSAP タイピング & 候補選択タイムライン */
function initDesktopHero(): void {
  const os = document.documentElement.dataset.os || 'android';
  if (os !== 'linux' && os !== 'windows') return;

  const root = document.querySelector<HTMLElement>(`[data-desktop-hero="${os}"]`);
  if (!root) return;

  const frames = window.__NAYUTA_HERO_FRAMES__?.[os];
  const beforeEl = root.querySelector<HTMLElement>('[data-d-before]');
  const selEl = root.querySelector<HTMLElement>('[data-d-sel]');
  const afterEl = root.querySelector<HTMLElement>('[data-d-after]');
  const popEl = root.querySelector<HTMLElement>('[data-d-pop]');
  const rows = [...root.querySelectorAll<HTMLElement>('[data-d-list] > li')];
  const cntEl = root.querySelector<HTMLElement>('[data-d-cnt]');
  const pauseBtn = root.querySelector<HTMLButtonElement>('[data-d-pause]');
  const caret = root.querySelector<HTMLElement>('.ime-caret');

  if (!frames?.length || !beforeEl || !selEl || !afterEl || !popEl) return;

  // カーソル点滅
  if (caret && !isHeadlessShot()) {
    gsap.to(caret, {
      opacity: 0.15,
      duration: 0.52,
      repeat: -1,
      yoyo: true,
      ease: 'sine.inOut',
    });
  }

  const baseFrame = frames[0];
  const setFrame = (f: DesktopHeroFrame) => {
    beforeEl.textContent = f.before;
    selEl.textContent = f.selected;
    afterEl.textContent = f.after;
    popEl.hidden = !f.open;
    rows.forEach((r, i) => r.classList.toggle('is-on', i === f.active));
    if (cntEl && f.active >= 0) {
      cntEl.textContent = cntEl.textContent.replace(
        /\d+\s*\/\s*\d+/,
        `${f.active + 1} / ${rows.length}`,
      );
    }
  };

  // 候補行をクリックするとその場でプレビュー切替できる
  let manualHold = false;
  rows.forEach((row, i) => {
    row.style.cursor = 'pointer';
    row.addEventListener('click', () => {
      manualHold = true;
      tl?.pause();
      if (pauseBtn) {
        pauseBtn.classList.add('is-paused');
        updatePauseBtn(true);
      }
      const word = row.querySelector('span:last-child')?.textContent || baseFrame.selected;
      setFrame({ ...baseFrame, selected: word, active: i, open: true });
      gsap.fromTo(row, { scale: 0.98 }, { scale: 1, duration: 0.22, ease: 'back.out(2)' });
    });
  });

  const wide = window.matchMedia('(min-width: 640px)');
  let tl: gsap.core.Timeline | null = null;
  let paused = false;

  const updatePauseBtn = (isPaused: boolean) => {
    if (!pauseBtn) return;
    pauseBtn.innerHTML = isPaused ? PLAY_SVG : PAUSE_SVG;
    pauseBtn.setAttribute('aria-pressed', isPaused ? 'true' : 'false');
    pauseBtn.setAttribute(
      'aria-label',
      isPaused
        ? pauseBtn.dataset.labelPlay || 'Play'
        : pauseBtn.dataset.labelPause || 'Pause',
    );
  };

  const buildTimeline = () => {
    tl?.kill();
    const typingText = 'にほんごのためのあたらしいへんかんえんじん';
    const progress = { n: 0 };

    tl = gsap.timeline({ repeat: -1, repeatDelay: 0.5 });
    // 1) 完成状態で少し静止
    tl.call(() => setFrame(baseFrame))
      .to({}, { duration: 1.7 })
      // 2) ポップアップを閉じて未変換の入力へ戻る
      .to(popEl, { y: -4, opacity: 0, duration: 0.18, ease: 'power2.in' })
      .call(() => {
        popEl.hidden = true;
        gsap.set(popEl, { clearProps: 'transform,opacity' });
        selEl.textContent = '';
        afterEl.textContent = '';
        beforeEl.textContent = '';
      })
      // 3) 1 文字ずつかな入力
      .to(progress, {
        n: typingText.length,
        duration: 0.85,
        ease: 'none',
        onUpdate: () => {
          beforeEl.textContent = typingText.slice(0, Math.round(progress.n));
        },
      })
      .to({}, { duration: 0.22 })
      // 4) ライブ変換で一括変換 + 候補ウィンドウが弾むように開く
      .call(() => {
        setFrame(baseFrame);
      })
      .fromTo(
        popEl,
        { y: -8, scale: 0.97, opacity: 0 },
        { y: 0, scale: 1, opacity: 1, duration: 0.28, ease: 'power3.out' },
      )
      .fromTo(
        rows,
        { y: 5, opacity: 0 },
        { y: 0, opacity: 1, duration: 0.2, stagger: 0.04, ease: 'power2.out' },
        '<0.04',
      )
      // 5) 次候補「返還」へ移動して「変換」へ戻す
      .to({}, { duration: 0.9 })
      .call(() => {
        const f2 = frames[3] || { ...baseFrame, selected: '返還', active: 1 };
        setFrame(f2);
      })
      .fromTo(selEl, { scale: 0.96 }, { scale: 1, duration: 0.2, ease: 'power2.out' })
      .to({}, { duration: 0.75 })
      .call(() => setFrame(baseFrame));
  };

  const syncMode = () => {
    if (!wide.matches || isHeadlessShot()) {
      tl?.pause(0);
      setFrame(baseFrame);
      if (pauseBtn) pauseBtn.hidden = true;
      return;
    }
    if (pauseBtn) {
      pauseBtn.hidden = false;
      updatePauseBtn(paused);
    }
    if (!tl) buildTimeline();
    if (!paused && !manualHold) tl?.play();
  };

  pauseBtn?.addEventListener('click', () => {
    paused = !paused;
    manualHold = false;
    pauseBtn.classList.toggle('is-paused', paused);
    updatePauseBtn(paused);
    if (paused) {
      tl?.pause(0);
      setFrame(baseFrame);
    } else {
      if (!tl) buildTimeline();
      tl?.restart();
    }
  });

  syncMode();
  wide.addEventListener('change', syncMode);
}

/** #compare: Zenzai 比較表のスクロール登場と棒グラフ伸長 */
function initCompareSection(): void {
  const sec = document.querySelector<HTMLElement>('#compare');
  if (!sec || isHeadlessShot()) return;
  const app = sec.querySelector<HTMLElement>('[data-compare-app]');
  if (!app) return;

  const bars = [...app.querySelectorAll<HTMLElement>('[data-cmp-bar]')];
  const speedRows = [...app.querySelectorAll<HTMLElement>('.cmp__item--speed')];

  gsap.from(app, {
    y: 24,
    opacity: 0,
    duration: 0.62,
    ease: 'power3.out',
    clearProps: 'transform,opacity',
    scrollTrigger: { trigger: app, start: 'top 86%', once: true },
  });

  if (bars.length) {
    bars.forEach((b) => {
      b.style.width = '0%';
    });
    gsap.to(bars, {
      width: (_i: number, el: HTMLElement) => `${el.dataset.cmpBar || '0'}%`,
      duration: 0.72,
      stagger: 0.055,
      ease: 'power3.out',
      scrollTrigger: { trigger: app, start: 'top 80%', once: true },
    });
  }

  if (speedRows.length) {
    gsap.from(speedRows, {
      y: 10,
      opacity: 0,
      duration: 0.45,
      stagger: 0.07,
      delay: 0.16,
      ease: 'power2.out',
      clearProps: 'transform,opacity',
      scrollTrigger: { trigger: app, start: 'top 78%', once: true },
    });
  }
}

/** #convert: スクロール進捗に直結して例文を切り替え、候補の横向きスコア棒グラフを伸ばして逆転を実演 */
function initConvertSection(): void {
  const sec = document.querySelector<HTMLElement>('#convert');
  if (!sec) return;
  const app = sec.querySelector<HTMLElement>('[data-convert-app]');
  if (!app) return;

  const cases = window.__NAYUTA_CONVERT_CASES__;
  if (!cases?.length) return;

  const readingEl = app.querySelector<HTMLElement>('[data-cv-reading]');
  const phaseEl = app.querySelector<HTMLElement>('[data-cv-phase]');
  const stepEl = app.querySelector<HTMLElement>('[data-cv-step]');
  const progressEl = app.querySelector<HTMLElement>('[data-cv-progress]');
  const cluesEl = app.querySelector<HTMLElement>('[data-cv-clues]');
  const candRows = [...app.querySelectorAll<HTMLElement>('[data-cv-cand]')];
  const caseBtns = [...app.querySelectorAll<HTMLButtonElement>('[data-cv-case]')];
  const carets = [...app.querySelectorAll<HTMLElement>('.case-item__caret')];
  const baseBars = candRows.map((r) => r.querySelector<HTMLElement>('.cand-bar__base')).filter((x): x is HTMLElement => !!x);
  const ctxBars = candRows.map((r) => r.querySelector<HTMLElement>('.cand-bar__ctx')).filter((x): x is HTMLElement => !!x);

  // 00..04 のテンプレート初期値を 01..05 へ整える
  caseBtns.forEach((btn, i) => {
    const numEl = btn.querySelector<HTMLElement>('.case-item__num');
    if (numEl) numEl.textContent = String(i + 1).padStart(2, '0');
  });

  if (carets.length && !isHeadlessShot()) {
    gsap.to(carets, {
      opacity: 0.12,
      duration: 0.52,
      repeat: -1,
      yoyo: true,
      ease: 'sine.inOut',
    });
  }

  let activeIdx = -1;
  let lastPhase = '';
  let barTl: gsap.core.Timeline | null = null;
  let pinTrigger: ScrollTrigger | null = null;

  const easeOut = (t: number) => 1 - Math.pow(1 - t, 2.2);
  const easeInOut = (t: number) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
  const clamp01 = (t: number) => Math.max(0, Math.min(1, t));

  const setPhase = (text: string, isCtx: boolean) => {
    if (!phaseEl || lastPhase === text) return;
    lastPhase = text;
    phaseEl.textContent = text;
    phaseEl.classList.toggle('is-ctx', isCtx);
  };

  /** 対象ケースのラベル・候補テキスト・手がかり・右ペイン active 状態を反映 */
  const applyCaseMeta = (idx: number) => {
    const c = cases[idx];
    if (!c) return;
    activeIdx = idx;

    if (readingEl) readingEl.textContent = c.reading;
    if (stepEl) stepEl.textContent = `${String(idx + 1).padStart(2, '0')} / ${String(cases.length).padStart(2, '0')}`;
    if (cluesEl) {
      cluesEl.textContent = c.clues.join(' · ');
    }

    caseBtns.forEach((btn, i) => {
      btn.classList.toggle('is-active', i === idx);
      btn.classList.toggle('is-done', i < idx);
      const comp = btn.querySelector<HTMLElement>('[data-cv-comp]');
      if (comp && i !== idx) comp.textContent = cases[i].winner;
    });

    candRows.forEach((row, i) => {
      const item = c.candidates[i];
      if (!item) return;
      const keyEl = row.querySelector<HTMLElement>('.cand-bar__k');
      const wordEl = row.querySelector<HTMLElement>('.cand-bar__word');
      if (keyEl) keyEl.textContent = item.key;
      if (wordEl) wordEl.textContent = item.word;
      row.classList.remove('is-on');
    });
  };

  /**
   * 1 ケース内の進行度 localP (0..1) をバー幅・選択状態・右ペインの文字へ直結させる
   * - 0.00..0.28: Stage 1（辞書・意味）の灰青バーが伸びる（対象語は読みのまま）
   * - 0.28..0.70: ModernBERT（文脈補正）の青バーが伸びて逆転する
   * - >= 0.56   : 勝者ハイライト＋対象語が読みから漢字へ切り替わる
   */
  const applyCaseProgress = (idx: number, localP: number, pulseOnLock: boolean) => {
    const c = cases[idx];
    if (!c) return;
    if (idx !== activeIdx) applyCaseMeta(idx);

    const p = clamp01(localP);
    const baseT = easeOut(clamp01(p / 0.28));
    const ctxT = easeInOut(clamp01((p - 0.28) / 0.42));

    baseBars.forEach((el, i) => {
      el.style.width = `${((c.candidates[i]?.basePct ?? 0) * baseT).toFixed(2)}%`;
    });
    ctxBars.forEach((el, i) => {
      el.style.width = `${((c.candidates[i]?.ctxPct ?? 0) * ctxT).toFixed(2)}%`;
    });

    const winIdx = Math.max(0, c.candidates.findIndex((item) => item.win));
    const locked = p >= 0.56;

    if (p < 0.28) {
      setPhase('Stage 1', false);
    } else if (p < 0.70) {
      setPhase('文脈補正', true);
    } else {
      setPhase('', false);
    }

    candRows.forEach((row, i) => row.classList.toggle('is-on', locked && i === winIdx));
    const activeComp = caseBtns[idx]?.querySelector<HTMLElement>('[data-cv-comp]');
    if (activeComp) {
      const nextWord = locked ? c.winner : c.reading;
      if (activeComp.textContent !== nextWord) {
        activeComp.textContent = nextWord;
        if (locked && pulseOnLock) {
          gsap.fromTo(activeComp, { opacity: 0.4 }, { opacity: 1, duration: 0.18, ease: 'power2.out' });
        }
      }
    }
  };

  /** 非ピン留め時（モバイルやクリック即時プレビュー）の時間ベース再生 */
  const playCase = (idx: number) => {
    barTl?.kill();
    const proxy = { p: 0 };
    applyCaseMeta(idx);
    applyCaseProgress(idx, 0, false);
    if (progressEl) gsap.set(progressEl, { scaleX: (idx + 1) / cases.length });
    barTl = gsap.timeline();
    barTl.to(proxy, {
      p: 1,
      duration: 1.05,
      ease: 'none',
      onUpdate: () => applyCaseProgress(idx, proxy.p, true),
    });
  };

  // 候補バーをクリックしたときはその候補を例文にプレビュー反映
  candRows.forEach((row, i) => {
    row.addEventListener('click', () => {
      barTl?.kill();
      const idx = Math.max(0, activeIdx);
      const c = cases[idx];
      const picked = c?.candidates[i];
      if (!picked) return;
      candRows.forEach((r, j) => r.classList.toggle('is-on', j === i));
      const activeComp = caseBtns[idx]?.querySelector<HTMLElement>('[data-cv-comp]');
      if (activeComp) {
        activeComp.textContent = picked.word;
        gsap.fromTo(activeComp, { opacity: 0.45 }, { opacity: 1, duration: 0.2, ease: 'power2.out' });
      }
      gsap.fromTo(row, { scale: 0.985 }, { scale: 1, duration: 0.22, ease: 'back.out(2)' });
    });
  });

  // 右側の例文クリックで該当ケースへ移動（ピン中は確定状態 localP=0.82 付近へ滑らかにスクロール）
  caseBtns.forEach((btn, i) => {
    btn.addEventListener('click', () => {
      if (pinTrigger) {
        const p = (i + 0.82) / cases.length;
        const targetY = pinTrigger.start + (pinTrigger.end - pinTrigger.start) * p;
        window.scrollTo({ top: targetY, behavior: 'smooth' });
      } else {
        playCase(i);
      }
    });
  });

  if (isHeadlessShot()) {
    applyCaseMeta(0);
    applyCaseProgress(0, 1, false);
    if (progressEl) gsap.set(progressEl, { scaleX: 1 / cases.length });
    return;
  }

  // 初期表示（スクロール前）は「Stage 1 の途中・まだ逆転前」にしておき、スクロールで伸びる余地を見せる
  applyCaseMeta(0);
  applyCaseProgress(0, 0.26, false);
  if (progressEl) gsap.set(progressEl, { scaleX: 0.04 });

  const mm = gsap.matchMedia();

  // デスクトップ: セクションをピン留めしてスクロール量とバーの伸長・逆転を完全連動
  mm.add('(min-width: 1024px)', () => {
    let entered = false;
    pinTrigger = ScrollTrigger.create({
      trigger: sec,
      start: 'top top',
      end: `+=${cases.length * 80}%`,
      pin: true,
      pinSpacing: true,
      anticipatePin: 1,
      onUpdate: (self) => {
        entered = true;
        if (progressEl) gsap.set(progressEl, { scaleX: Math.max(0.02, self.progress) });
        const scaled = self.progress * cases.length;
        const nextIdx = Math.min(cases.length - 1, Math.floor(scaled));
        const localP = self.progress >= 0.999 ? 1 : scaled - nextIdx;
        applyCaseProgress(nextIdx, localP, true);
      },
      onLeaveBack: () => {
        if (!entered) return;
        applyCaseProgress(0, 0.26, false);
        if (progressEl) gsap.set(progressEl, { scaleX: 0.04 });
      },
    });
    return () => {
      pinTrigger?.kill();
      pinTrigger = null;
    };
  });

  // タブレット / モバイル: ピン留めせず表示時アニメーション＋タップ切替
  mm.add('(max-width: 1023px)', () => {
    const st = ScrollTrigger.create({
      trigger: app,
      start: 'top 78%',
      once: true,
      onEnter: () => playCase(0),
    });
    return () => st.kill();
  });
}

/** #features: 4枚のカードと各 Desktop UI パネルのモーション */
function initFeaturesSection(): void {
  const sec = document.querySelector<HTMLElement>('#features');
  if (!sec || isHeadlessShot()) return;

  const cards = [...sec.querySelectorAll<HTMLElement>('.card')];
  cards.forEach((card, i) => {
    gsap.from(card, {
      y: 30,
      opacity: 0,
      duration: 0.65,
      delay: (i % 2) * 0.1,
      ease: 'power3.out',
      clearProps: 'transform,opacity',
      scrollTrigger: {
        trigger: card,
        start: 'top 86%',
        once: true,
      },
    });
  });

  // 表示中の Desktop UI カード内の細かい動き（Linux / Windows）
  const os = document.documentElement.dataset.os || 'android';
  if (os !== 'linux' && os !== 'windows') return;

  const activePanels = [...sec.querySelectorAll<HTMLElement>(`.panel.os-${os}`)];
  activePanels.forEach((panel, idx) => {
    const pop = panel.querySelector<HTMLElement>('.dcard__pop');
    const popRows = [...panel.querySelectorAll<HTMLElement>('.dcard__pop > div')];
    const engRows = [...panel.querySelectorAll<HTMLElement>('.dedit__row')];
    const segs = [...panel.querySelectorAll<HTMLElement>('.dseg')];
    const caret = panel.querySelector<HTMLElement>('.ime-caret');
    const activeSeg = panel.querySelector<HTMLElement>('.dsegs .is-on');

    if (caret) {
      gsap.to(caret, {
        opacity: 0.15,
        duration: 0.52,
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut',
      });
    }

    if (pop) {
      gsap.from(pop, {
        y: 12,
        opacity: 0,
        duration: 0.45,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
        scrollTrigger: { trigger: panel, start: 'top 82%', once: true },
      });
      if (popRows.length) {
        gsap.from(popRows, {
          y: 5,
          opacity: 0,
          duration: 0.3,
          stagger: 0.05,
          delay: 0.15,
          ease: 'power2.out',
          clearProps: 'transform,opacity',
          scrollTrigger: { trigger: panel, start: 'top 82%', once: true },
        });
      }
    }

    if (engRows.length) {
      gsap.from(engRows, {
        x: -14,
        opacity: 0,
        duration: 0.48,
        stagger: 0.12,
        ease: 'power2.out',
        clearProps: 'transform,opacity',
        scrollTrigger: { trigger: panel, start: 'top 82%', once: true },
      });
    }

    if (segs.length) {
      gsap.from(segs, {
        y: 8,
        opacity: 0,
        duration: 0.35,
        stagger: 0.06,
        ease: 'back.out(1.6)',
        clearProps: 'transform,opacity',
        scrollTrigger: { trigger: panel, start: 'top 82%', once: true },
      });
    }

    // 0 番目（ライブ変換）と 2 番目（文節）の候補行をクリックで切替可能に
    if ((idx === 0 || idx === 2) && popRows.length) {
      popRows.forEach((r) => {
        r.style.cursor = 'pointer';
        r.addEventListener('click', () => {
          popRows.forEach((o) => o.classList.remove('is-on'));
          r.classList.add('is-on');
          const word = r.querySelector('span:last-child')?.textContent;
          if (activeSeg && word) activeSeg.textContent = word;
          gsap.fromTo(r, { scale: 0.98 }, { scale: 1, duration: 0.2, ease: 'back.out(2)' });
        });
      });
    }
  });
}

/** #engine: パイプライン段の順次点灯と計測値のカウントアップ */
function initEngineSection(): void {
  const sec = document.querySelector<HTMLElement>('#engine');
  if (!sec || isHeadlessShot()) return;

  const specRows = [...sec.querySelectorAll<HTMLElement>('.rows > li')];
  const card = sec.querySelector<HTMLElement>('.ctx.ui');
  const stageRows = [...sec.querySelectorAll<HTMLElement>('.ctx__row')];

  if (specRows.length) {
    gsap.from(specRows, {
      x: -14,
      opacity: 0,
      duration: 0.45,
      stagger: 0.07,
      ease: 'power2.out',
      clearProps: 'transform,opacity',
      scrollTrigger: { trigger: sec, start: 'top 80%', once: true },
    });
  }

  if (card) {
    gsap.from(card, {
      y: 26,
      opacity: 0,
      duration: 0.65,
      ease: 'power3.out',
      clearProps: 'transform,opacity',
      scrollTrigger: { trigger: card, start: 'top 84%', once: true },
    });
  }

  if (stageRows.length) {
    gsap.from(stageRows, {
      y: 12,
      opacity: 0,
      duration: 0.45,
      stagger: 0.12,
      delay: 0.12,
      ease: 'power2.out',
      clearProps: 'transform,opacity',
      scrollTrigger: { trigger: card || sec, start: 'top 82%', once: true },
    });
  }

  // 右側カード内の数値（494 KB / 5.23 ms / 55.95%）をカウントアップ
  sec.querySelectorAll<HTMLElement>('.ctx__out').forEach((el) => {
    const raw = el.textContent || '';
    const m = raw.match(/(\d+(?:\.\d+)?)/);
    if (!m) return;
    const target = parseFloat(m[1]);
    const decimals = (m[1].split('.')[1] || '').length;
    const prefix = raw.slice(0, m.index ?? 0);
    const suffix = raw.slice((m.index ?? 0) + m[1].length);
    const obj = { val: 0 };

    ScrollTrigger.create({
      trigger: el,
      start: 'top 88%',
      once: true,
      onEnter: () => {
        gsap.to(obj, {
          val: target,
          duration: 0.95,
          ease: 'power3.out',
          onUpdate: () => {
            el.textContent = `${prefix}${obj.val.toFixed(decimals)}${suffix}`;
          },
          onComplete: () => {
            el.textContent = raw;
          },
        });
      },
    });
  });
}

/** #privacy / #download / #contact のスクロール登場 */
function initLowerSections(): void {
  if (isHeadlessShot()) return;

  const privacy = document.querySelector<HTMLElement>('#privacy');
  if (privacy) {
    gsap.from(privacy.querySelectorAll('.rows > li, .stack-4 > p'), {
      y: 14,
      opacity: 0,
      duration: 0.45,
      stagger: 0.06,
      ease: 'power2.out',
      clearProps: 'transform,opacity',
      scrollTrigger: { trigger: privacy, start: 'top 80%', once: true },
    });
  }

  const download = document.querySelector<HTMLElement>('#download');
  if (download) {
    const rel = download.querySelector<HTMLElement>('.rel.ui');
    const relItems = [...download.querySelectorAll<HTMLElement>('.rel__list > li')];
    const mine = download.querySelector<HTMLElement>('.rel__mine');
    if (rel) {
      gsap.from(rel, {
        y: 26,
        opacity: 0,
        duration: 0.65,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
        scrollTrigger: { trigger: rel, start: 'top 84%', once: true },
      });
    }
    if (relItems.length) {
      gsap.from(relItems, {
        x: -10,
        opacity: 0,
        duration: 0.38,
        stagger: 0.06,
        delay: 0.1,
        ease: 'power2.out',
        clearProps: 'transform,opacity',
        scrollTrigger: { trigger: rel || download, start: 'top 84%', once: true },
      });
    }
    if (mine && getComputedStyle(mine).display !== 'none') {
      gsap.from(mine, {
        scale: 0.75,
        opacity: 0,
        duration: 0.45,
        delay: 0.3,
        ease: 'back.out(2)',
        clearProps: 'transform,opacity',
        scrollTrigger: { trigger: rel || download, start: 'top 84%', once: true },
      });
    }
  }

  const contact = document.querySelector<HTMLElement>('#contact .closing__cta');
  if (contact) {
    gsap.from(contact, {
      y: 22,
      opacity: 0,
      duration: 0.65,
      ease: 'power3.out',
      clearProps: 'transform,opacity',
      scrollTrigger: { trigger: contact, start: 'top 86%', once: true },
    });
  }
}

function start(): void {
  if (!shouldAnimate()) return;
  initHeroParallax();
  initDesktopHero();
  initCompareSection();
  initConvertSection();
  initFeaturesSection();
  initEngineSection();
  initLowerSections();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', start, { once: true });
} else {
  start();
}
