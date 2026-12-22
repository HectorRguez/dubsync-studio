(() => {
  'use strict';

  const CLIP_NAMES = {
    '01_tears_of_steel': 'Tears of Steel',
    '05_wh_press_briefing': 'White House',
    '06_artemis2_briefing': 'NASA Artemis II',
    '02_nasa_mars_report': 'NASA Mars Report',
    '04_nasa_iss_chat': 'NASA ISS Chat',
  };
  const CLIP_ASPECTS = {
    '01_tears_of_steel': '1280 / 534',
  };
  const TRACK_NAMES = {
    original: 'Original',
    dubsync: 'LibreDub',
    heygen_precision: 'HeyGen',
    elevenlabs_lipsync: 'ElevenLabs',
    elevenlabs_sync2: 'ElevenLabs + Sync v2',
    elevenlabs_sync2_pro: 'ElevenLabs + Sync v2 Pro',
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const clipKey = (id) => id.replace(/_es$/, '');
  const posterFor = (key) => `posters/${key}.webp`;

  const clock = (s) => {
    s = Math.max(0, Math.floor(s + 0.0001));
    const m = Math.floor(s / 60);
    return m + ':' + String(s % 60).padStart(2, '0');
  };
  const usd = (v) => {
    if (!v) return '—';
    const cents = v * 100;
    return '$' + (Math.abs(cents - Math.round(cents)) > 1e-6 ? v.toFixed(3) : v.toFixed(2));
  };
  const secs = (v) => v.toFixed(2) + ' s';

  const svg = (cls, body) => `<svg class="ic ${cls}" viewBox="0 0 24 24" aria-hidden="true">${body}</svg>`;
  const ICON = {
    play: svg('ic-play', '<path class="i-fill" d="M8.5 5.6v12.8L18.6 12z"/>'),
    pause: svg('ic-pause', '<path class="i-fill" d="M7.2 5.6h3v12.8h-3zM13.8 5.6h3v12.8h-3z"/>'),
    sound: svg('ic-sound', '<path class="i-fill" d="M4.5 9.6h3l4.2-3.5v11.8l-4.2-3.5h-3z"/><path class="i-line" d="M15.3 9.2a4 4 0 0 1 0 5.6M17.9 6.6a7.6 7.6 0 0 1 0 10.8"/>'),
    muted: svg('ic-muted', '<path class="i-fill" d="M4.5 9.6h3l4.2-3.5v11.8l-4.2-3.5h-3z"/><path class="i-line" d="M15.8 9.6l4.8 4.8M20.6 9.6l-4.8 4.8"/>'),
    full: svg('ic-full', '<path class="i-line" d="M5 9.5V5h4.5M14.5 5H19v4.5M19 14.5V19h-4.5M9.500 19H5v-4.5"/>'),
  };
  const fill = (sel, html, root = document) => $$(sel, root).forEach((n) => { n.innerHTML = html; });

  const players = [];
  function wire(wrap, video, labelEl, name) {
    players.push(video);
    const label = (verb) => labelEl && labelEl.setAttribute('aria-label', name ? verb + ' ' + name : verb);
    label('Play');
    video.addEventListener('play', () => {
      players.forEach((v) => { if (v !== video && !v.paused) v.pause(); });
      wrap.classList.add('is-playing', 'is-started');
      wrap.classList.remove('is-error');
      label('Pause');
    });
    const stop = () => { wrap.classList.remove('is-playing'); label('Play'); };
    video.addEventListener('pause', stop);
    video.addEventListener('ended', stop);
    video.addEventListener('error', () => {
      wrap.classList.remove('is-playing');
      if (video.dataset.tried) wrap.classList.add('is-error');
    });
  }
  const toggle = (video) => {
    video.dataset.tried = '1';
    if (video.paused || video.ended) video.play().catch(() => {}); else video.pause();
  };

  function swap(wrap, video, src) {
    if (video.dataset.src === src) return;
    const started = wrap.classList.contains('is-started');
    const at = video.currentTime || 0;
    const wasPlaying = !video.paused && !video.ended;
    video.dataset.src = src;
    wrap.classList.remove('is-error');
    video.src = src;
    if (!started) return;
    video.addEventListener('loadedmetadata', () => {
      try { video.currentTime = Math.min(at, Math.max(0, (video.duration || at) - 0.15)); } catch (e) {}
      if (wasPlaying) video.play().catch(() => {});
    }, { once: true });
    video.load();
  }

  function syncThumb(group) {
    const thumb = $('.thumb', group);
    const on = $('.opt[aria-pressed="true"]', group);
    if (!thumb || !on) return;
    thumb.style.width = on.offsetWidth + 'px';
    thumb.style.height = on.offsetHeight + 'px';
    thumb.style.transform = `translate(${on.offsetLeft}px, ${on.offsetTop}px)`;
  }
  const syncAllThumbs = () => $$('.seg').forEach(syncThumb);
  function press(group, btn) {
    $$('.opt', group).forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
    syncThumb(group);
    if (group.classList.contains('scroll-x') && btn.scrollIntoView && group.scrollWidth > group.clientWidth) {
      group.scrollTo({ left: btn.offsetLeft - (group.clientWidth - btn.offsetWidth) / 2, behavior: 'smooth' });
    }
  }

  // One label style for every language switcher: the language's own name, and "Original" for the source track.
  const LANG_NAMES = { en: 'English', es: 'Español', fr: 'Français' };
  function langLabel(btn, code, isOriginal) {
    const name = LANG_NAMES[String(code).toLowerCase()] || String(code).toUpperCase();
    btn.append(el('span', 'opt-t', isOriginal ? 'Original' : name));
    const full = isOriginal ? `Original (${name})` : name;
    btn.title = full;
    btn.setAttribute('aria-label', full);
  }

  function wireHudPlayer(stageEl, videoEl, playBtns, seekEl, curEl, durEl, muteBtn, fsBtn, fallbackDurS) {
    wire(stageEl, videoEl, null, '');
    const setPlayLabels = () => playBtns.forEach((b) => b.setAttribute('aria-label', videoEl.paused ? 'Play' : 'Pause'));
    ['play', 'pause', 'ended'].forEach((ev) => videoEl.addEventListener(ev, setPlayLabels));
    setPlayLabels();
    playBtns.forEach((b) => b.addEventListener('click', () => toggle(videoEl)));

    const total = () => (isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : fallbackDurS());
    const paint = () => {
      const d = total();
      const t = Math.min(videoEl.currentTime || 0, d);
      if (curEl) curEl.textContent = clock(t);
      if (durEl) durEl.textContent = clock(d);
      if (seekEl && !seekEl.matches(':active') && d > 0) {
        seekEl.value = String(Math.round((t / d) * 1000));
        seekEl.style.setProperty('--p', (t / d) * 100 + '%');
      }
    };
    let raf = 0;
    const tick = () => { paint(); raf = videoEl.paused ? 0 : requestAnimationFrame(tick); };
    videoEl.addEventListener('play', () => { if (!raf) raf = requestAnimationFrame(tick); });
    ['timeupdate', 'loadedmetadata', 'seeked', 'ended'].forEach((ev) => videoEl.addEventListener(ev, paint));

    if (seekEl) {
      seekEl.addEventListener('input', () => {
        const ratio = Number(seekEl.value) / 1000;
        seekEl.style.setProperty('--p', ratio * 100 + '%');
        if (isFinite(videoEl.duration)) videoEl.currentTime = ratio * videoEl.duration;
        else if (curEl) curEl.textContent = clock(ratio * fallbackDurS());
      });
      seekEl.addEventListener('change', () => {
        if (isFinite(videoEl.duration)) return;
        const ratio = Number(seekEl.value) / 1000;
        stageEl.classList.add('is-started');
        videoEl.addEventListener('loadedmetadata', () => { videoEl.currentTime = ratio * videoEl.duration; }, { once: true });
        videoEl.preload = 'metadata';
        videoEl.load();
      });
    }
    if (muteBtn) {
      muteBtn.setAttribute('aria-label', 'Mute');
      muteBtn.addEventListener('click', () => {
        videoEl.muted = !videoEl.muted;
        stageEl.classList.toggle('is-muted', videoEl.muted);
        muteBtn.setAttribute('aria-label', videoEl.muted ? 'Unmute' : 'Mute');
      });
    }
    if (fsBtn) {
      fsBtn.setAttribute('aria-label', 'Full screen');
      fsBtn.addEventListener('click', () => {
        if (document.fullscreenElement) document.exitFullscreen();
        else if (stageEl.requestFullscreen) stageEl.requestFullscreen().catch(() => {});
        else if (videoEl.webkitEnterFullscreen) videoEl.webkitEnterFullscreen();
      });
    }
    return paint;
  }

  // One player for every clip below the hero: stage, centre play button, HUD and an in-player switcher.
  // `tracks` is [{ id, src, durationS, ours, label(btn) }]; `onSelect(track)` runs after a switch.
  function buildPlayer({ posterKey, aspect, durationS, tracks, startId, switcherClass, switcherLabel, onSelect }) {
    const player = el('div', 'player');
    const stage = el('div', 'stage');
    if (aspect) stage.style.setProperty('--ar', aspect);
    const video = el('video');
    video.playsInline = true;
    video.preload = 'none';
    video.addEventListener('loadedmetadata', () => {
      if (video.videoWidth && video.videoHeight) {
        stage.style.setProperty('--ar', `${video.videoWidth} / ${video.videoHeight}`);
      }
    });
    const bigplay = el('button', 'stage-hit');
    bigplay.type = 'button';
    bigplay.innerHTML = `<span class="glyph">${ICON.play}${ICON.pause}</span>`;
    const msg = el('p', 'stage-msg', 'This video could not load. Check your connection and press play again.');

    const hud = el('div', 'hud glass-dark fade');
    const playBtn = el('button', 'hb');
    playBtn.type = 'button';
    playBtn.innerHTML = ICON.play + ICON.pause;
    const curEl = el('span', 't num', '0:00');
    const seekEl = el('input');
    seekEl.type = 'range';
    seekEl.min = '0';
    seekEl.max = '1000';
    seekEl.step = '1';
    seekEl.value = '0';
    seekEl.setAttribute('data-seek', '');
    seekEl.setAttribute('aria-label', 'Seek');
    const durEl = el('span', 't num', clock(durationS));
    const muteBtn = el('button', 'hb');
    muteBtn.type = 'button';
    muteBtn.setAttribute('data-mute', '');
    muteBtn.innerHTML = ICON.sound + ICON.muted;
    const fsBtn = el('button', 'hb');
    fsBtn.type = 'button';
    fsBtn.setAttribute('data-fs', '');
    fsBtn.innerHTML = ICON.full;
    hud.append(playBtn, curEl, seekEl, durEl, muteBtn, fsBtn);

    const tracksEl = el('div', switcherClass);
    tracksEl.setAttribute('role', 'group');
    tracksEl.setAttribute('aria-label', switcherLabel);
    tracksEl.append(el('span', 'thumb'));

    stage.append(video, bigplay, msg, tracksEl, hud);
    player.append(stage);

    let track = tracks.find((t) => t.id === startId) || tracks[0];
    video.poster = posterFor(posterKey);
    video.src = track.src;
    video.dataset.src = video.src;

    const paintTime = wireHudPlayer(
      player, video, [playBtn, bigplay], seekEl, curEl, durEl, muteBtn, fsBtn,
      () => track.durationS || durationS,
    );

    function select(id) {
      const next = tracks.find((t) => t.id === id);
      if (!next || next === track) return;
      track = next;
      press(tracksEl, $(`.opt[data-id="${id}"]`, tracksEl));
      swap(player, video, track.src);
      paintTime();
      if (onSelect) onSelect(track);
    }

    tracks.forEach((t) => {
      const b = el('button', 'opt');
      b.type = 'button';
      b.dataset.id = t.id;
      b.setAttribute('aria-pressed', String(t === track));
      if (t.ours) b.classList.add('is-ours');
      t.label(b);
      b.addEventListener('click', () => select(t.id));
      tracksEl.append(b);
    });

    paintTime();
    return { player, select, current: () => track };
  }

  const clipHead = (name, duration) => {
    const head = el('div', 'cmp-head');
    head.append(el('h3', 'cmp-title', name), el('span', 'cmp-dur num', duration));
    return head;
  };

  function buildComparisonCard(clip, url) {
    const key = clipKey(clip.id);
    const name = CLIP_NAMES[key] || clip.title;
    const block = el('article', 'cmp-block');

    const sheet = el('div', 'sheet glass');
    const scroller = el('div', 'scroll-x');
    const table = el('table');
    table.innerHTML = `
      <thead>
        <tr>
          <th scope="col">Provider</th>
          <th scope="col" class="num">Clip</th>
          <th scope="col" class="num">$/min</th>
          <th scope="col" class="num">Time</th>
          <th scope="col" class="num">Duration / Drift</th>
        </tr>
      </thead>`;
    const tbody = el('tbody');
    table.append(tbody);
    scroller.append(table);
    sheet.append(scroller);

    const p = buildPlayer({
      posterKey: key,
      aspect: CLIP_ASPECTS[key],
      durationS: clip.sourceDurationS,
      tracks: clip.tracks.map((t) => ({
        id: t.id,
        src: url(t.file),
        durationS: t.durationS,
        ours: t.highlight,
        label: (b) => b.append(el('span', 'opt-t', TRACK_NAMES[t.id] || t.provider)),
      })),
      startId: clip.defaultTrackId,
      switcherClass: 'tracks hero-langs glass-dark seg scroll-x',
      switcherLabel: name + ' provider',
      onSelect: (t) => $$('tr', tbody).forEach((tr) => tr.classList.toggle('is-active', tr.dataset.track === t.id)),
    });
    block.append(clipHead(name, clock(clip.sourceDurationS)), p.player, sheet);

    clip.tracks
      .filter((t) => t.id !== 'original')
      .forEach((t) => {
        const tr = el('tr');
        tr.dataset.track = t.id;
        if (t.highlight) tr.classList.add('is-ours');
        if (t.id === p.current().id) tr.classList.add('is-active');

        const th = el('th', 'c-provider');
        th.scope = 'row';
        th.append(el('span', 'p-name', t.provider), el('span', 'p-tier', t.tier));

        const drift = t.durationS - clip.sourceDurationS;
        const dur = el('td', 'num c-duration');
        dur.append(el('span', 'd-len', secs(t.durationS)));
        const d = el('span', 'd-drift', (drift > 0.004 ? '+' : drift < -0.004 ? '−' : '') + secs(Math.abs(drift)));
        if (Math.abs(drift) < 0.005) d.classList.add('is-zero');
        dur.append(' ', d);

        const cell = (text) => { const td = el('td', 'num', text); if (text === '—') td.classList.add('is-empty'); return td; };
        tr.append(th, cell(usd(t.costUsd)), cell(usd(t.costPerMinUsd)), cell(t.runtimeS ? clock(Math.round(t.runtimeS)) : '—'), dur);
        tr.addEventListener('click', () => p.select(t.id));
        tbody.append(tr);
      });

    return block;
  }

  // Extra samples use the same player; the switcher picks the language.
  function buildSampleCard(sample, url) {
    const name = CLIP_NAMES[sample.id] || sample.title;
    const [m, s] = String(sample.durationLabel || '').split(':').map(Number);
    const durationS = isFinite(m) && isFinite(s) ? m * 60 + s : 0;
    const idOf = (t) => String(t.code).toLowerCase();
    const start = sample.tracks[sample.defaultIndex] || sample.tracks[0];
    const block = el('article', 'sample-block');
    const p = buildPlayer({
      posterKey: sample.id,
      aspect: CLIP_ASPECTS[sample.id],
      durationS,
      tracks: sample.tracks.map((t) => ({
        id: idOf(t),
        src: url(t.file),
        label: (b) => langLabel(b, t.code, /^original/i.test(t.lang)),
      })),
      startId: idOf(start),
      switcherClass: 'hero-langs glass-dark seg scroll-x',
      switcherLabel: name + ' language',
    });
    block.append(clipHead(name, sample.durationLabel || clock(durationS)), p.player);
    return block;
  }

  function boot(DATA) {
    const CDN = String(DATA.cdnBase || '').replace(/\/+$/, '');
    const url = (file) => CDN + '/' + file;

    fill('[data-demo-play]', ICON.play + ICON.pause);
    fill('[data-demo-bigplay]', `<span class="glyph">${ICON.play}${ICON.pause}</span>`);
    fill('[data-demo-mute]', ICON.sound + ICON.muted);
    fill('[data-demo-fs]', ICON.full);

    /* ---------- screen-wide interactive hero ---------- */
    if (DATA.demo && Array.isArray(DATA.demo.tracks) && DATA.demo.tracks.length) {
      const dStage = $('[data-demo-stage]');
      const dVideo = $('[data-demo-video]');
      const dTracksEl = $('[data-demo-tracks]');
      let dTrack = DATA.demo.tracks.find((t) => t.id === DATA.demo.defaultTrackId) || DATA.demo.tracks[0];

      dVideo.poster = DATA.demo.poster || posterFor('01_tears_of_steel');
      dVideo.src = url(dTrack.file);
      dVideo.dataset.src = dVideo.src;
      $$('[data-ambient]').forEach((n) => { n.style.backgroundImage = `url("${dVideo.poster}")`; });

      // Live ambient under-glow synced to the hero video frame (falls back to poster before playback / if CORS blocked)
      const glowCanvas = $('[data-hero-glow]');
      if (glowCanvas && glowCanvas.getContext) {
        const gctx = glowCanvas.getContext('2d');
        const posterImg = new Image();
        posterImg.onload = () => {
          try { gctx.drawImage(posterImg, 0, 0, glowCanvas.width, glowCanvas.height); } catch (e) {}
        };
        posterImg.src = dVideo.poster;
        let glowRaf = 0;
        const paintGlow = () => {
          if (dVideo.readyState >= 2) {
            try { gctx.drawImage(dVideo, 0, 0, glowCanvas.width, glowCanvas.height); } catch (e) {}
          }
          glowRaf = dVideo.paused || dVideo.ended ? 0 : requestAnimationFrame(paintGlow);
        };
        dVideo.addEventListener('play', () => { if (!glowRaf) glowRaf = requestAnimationFrame(paintGlow); });
        ['seeked', 'loadeddata'].forEach((ev) => dVideo.addEventListener(ev, () => {
          if (dVideo.readyState >= 2) {
            try { gctx.drawImage(dVideo, 0, 0, glowCanvas.width, glowCanvas.height); } catch (e) {}
          }
        }));
      }

      const paintDemo = wireHudPlayer(
        dStage,
        dVideo,
        $$('[data-demo-play], [data-demo-bigplay]'),
        $('[data-demo-seek]'),
        $('[data-demo-cur]'),
        $('[data-demo-dur]'),
        $('[data-demo-mute]'),
        $('[data-demo-fs]'),
        () => DATA.demo.durationS || 28.0,
      );

      DATA.demo.tracks.forEach((t) => {
        const b = el('button', 'opt');
        b.type = 'button';
        b.dataset.id = t.id;
        b.setAttribute('aria-pressed', String(t.id === dTrack.id));
        langLabel(b, t.id, /^original/i.test(t.label));
        b.addEventListener('click', () => {
          if (t === dTrack) return;
          dTrack = t;
          press(dTracksEl, b);
          swap(dStage, dVideo, url(dTrack.file));
        });
        dTracksEl.append(b);
      });
      paintDemo();
    }

    /* ---------- stacked comparisons ---------- */
    const compareList = $('[data-compare-list]');
    DATA.comparisons.forEach((c) => {
      compareList.append(buildComparisonCard(c, url));
    });

    /* ---------- languages ---------- */
    const langsEl = $('[data-langs]');
    const compared = new Set(DATA.comparisons.map((c) => clipKey(c.id)));
    DATA.languages.filter((l) => !compared.has(l.id)).forEach((l) => langsEl.append(buildSampleCard(l, url)));

    const ready = () => {
      syncAllThumbs();
      requestAnimationFrame(() => $$('.seg').forEach((g) => g.classList.add('is-ready')));
    };
    ready();
    window.addEventListener('resize', syncAllThumbs);
    window.addEventListener('load', syncAllThumbs);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(syncAllThumbs);
  }

  /* ---------- quick start: copy the command ---------- */
  const copyBtn = $('[data-copy]');
  const copySrc = $('[data-copy-src]');
  if (copyBtn && copySrc) {
    copyBtn.addEventListener('click', () => {
      // the install line only, without the "$ " prompt, so it pastes straight into a shell
      const text = copySrc.textContent.replace(/^\$\s*/, '').replace(/\s+/g, ' ').trim();
      const done = () => {
        copyBtn.textContent = 'Copied';
        copyBtn.classList.add('is-done');
        setTimeout(() => { copyBtn.textContent = 'Copy'; copyBtn.classList.remove('is-done'); }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, () => {});
    });
  }

  /* ---------- pipeline: keep every stage blurb on the same number of lines ---------- */
  // Line breaks depend on each sentence's words, so equal lengths alone do not guarantee equal
  // line counts. Blurbs that come up short are narrowed a few pixels until they match the longest.
  const blurbs = $$('.pstep p');
  const lineCount = (p) => Math.round(p.getBoundingClientRect().height / parseFloat(getComputedStyle(p).lineHeight));
  function evenBlurbs() {
    blurbs.forEach((p) => { p.style.maxWidth = ''; });
    const target = Math.max(...blurbs.map(lineCount));
    blurbs.forEach((p) => {
      if (lineCount(p) === target) return;
      let lo = p.clientWidth / 2;
      let hi = p.clientWidth;
      for (let i = 0; i < 9; i++) {
        const mid = (lo + hi) / 2;
        p.style.maxWidth = mid + 'px';
        if (lineCount(p) >= target) lo = mid; else hi = mid;
      }
      p.style.maxWidth = Math.floor(lo) + 'px';
    });
  }
  if (blurbs.length > 1) {
    // Re-run whenever the pipeline's width changes for any reason (window resize, fonts, scrollbars).
    let raf = 0;
    const schedule = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(evenBlurbs); };
    evenBlurbs();
    const flow = blurbs[0].closest('.pipe-flow');
    if (flow && 'ResizeObserver' in window) {
      let lastW = 0;
      new ResizeObserver((entries) => {
        const w = Math.round(entries[0].contentRect.width);
        if (w !== lastW) { lastW = w; schedule(); }
      }).observe(flow);
    }
    window.addEventListener('resize', schedule);
    window.addEventListener('load', schedule);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(schedule);
  }

  /* ---------- masthead: fade content under it once the page has scrolled ---------- */
  const markScrolled = () => document.documentElement.classList.toggle('is-scrolled', window.scrollY > 8);
  window.addEventListener('scroll', markScrolled, { passive: true });
  markScrolled();

  /* ---------- masthead: mark the section in view ---------- */
  const navLinks = $$('[data-nav] a');
  if (navLinks.length && 'IntersectionObserver' in window) {
    const linkFor = (id) => navLinks.find((a) => a.getAttribute('href') === '#' + id);
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        const on = linkFor(e.target.id);
        navLinks.forEach((a) => { if (a === on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
      });
    }, { rootMargin: '-45% 0px -50% 0px' });
    $$('section[id]').forEach((s) => spy.observe(s));
  }

  fetch('benchmarks.json')
    .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .then(boot)
    .catch((err) => console.error('Failed to load benchmarks.json:', err));
})();
