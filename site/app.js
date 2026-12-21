(() => {
  'use strict';

  const CLIP_NAMES = {
    '01_tears_of_steel': 'Tears of Steel',
    '05_wh_press_briefing': 'White House',
    '06_artemis2_briefing': 'NASA Artemis II',
    '02_nasa_mars_report': 'NASA Mars Report',
    '04_nasa_iss_chat': 'NASA ISS Chat',
  };
  const TRACK_NAMES = {
    original: 'Original',
    dubsync: 'DubSync Studio',
    heygen_precision: 'HeyGen',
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
  const fill = (sel, html) => $$(sel).forEach((n) => { n.innerHTML = html; });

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
  function reset(wrap, video, src, poster) {
    video.pause();
    wrap.classList.remove('is-started', 'is-playing', 'is-error');
    video.dataset.src = src;
    video.poster = poster;
    video.src = src;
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

  function boot(DATA) {
    const CDN = String(DATA.cdnBase || '').replace(/\/+$/, '');
    const url = (file) => CDN + '/' + file;

    fill('[data-play], [data-demo-play]', ICON.play + ICON.pause);
    fill('[data-bigplay], [data-demo-bigplay]', `<span class="glyph">${ICON.play}${ICON.pause}</span>`);
    fill('[data-mute], [data-demo-mute]', ICON.sound + ICON.muted);
    fill('[data-fs], [data-demo-fs]', ICON.full);

    /* ---------- interactive hero switcher ---------- */
    if (DATA.demo && Array.isArray(DATA.demo.tracks) && DATA.demo.tracks.length) {
      const dStage = $('[data-demo-stage]');
      const dVideo = $('[data-demo-video]');
      const dTracksEl = $('[data-demo-tracks]');
      let dTrack = DATA.demo.tracks.find((t) => t.id === DATA.demo.defaultTrackId) || DATA.demo.tracks[0];

      dVideo.poster = DATA.demo.poster || posterFor('01_tears_of_steel');
      dVideo.src = url(dTrack.file);
      dVideo.dataset.src = dVideo.src;
      $$('[data-ambient]').forEach((n) => { n.style.backgroundImage = `url("${dVideo.poster}")`; });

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
        if (t.highlight) b.classList.add('is-ours');
        b.append(el('span', 'opt-t', t.label));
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

    /* ---------- compare ---------- */
    const stage = $('[data-stage]');
    const video = $('[data-video]');
    const clipsEl = $('[data-clips]');
    const tracksEl = $('[data-tracks]');
    const tbody = $('[data-table]');

    let clip = DATA.comparisons[0];
    let track = clip.tracks.find((t) => t.id === clip.defaultTrackId) || clip.tracks[0];

    const paintTime = wireHudPlayer(
      stage,
      video,
      $$('[data-play], [data-bigplay]'),
      $('[data-seek]', stage),
      $('[data-cur]'),
      $('[data-dur]'),
      $('[data-mute]'),
      $('[data-fs]'),
      () => track.durationS,
    );

    function renderTable() {
      tbody.textContent = '';
      clip.tracks
        .filter((t) => t.id !== 'original')
        .forEach((t) => {
          const tr = el('tr');
          tr.dataset.track = t.id;
          if (t.highlight) tr.classList.add('is-ours');
          if (t.id === track.id) tr.classList.add('is-active');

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
          tr.addEventListener('click', () => selectTrack(t.id));
          tbody.append(tr);
        });
    }

    function selectTrack(id) {
      const next = clip.tracks.find((t) => t.id === id);
      if (!next || next === track) return;
      track = next;
      press(tracksEl, $(`.opt[data-id="${id}"]`, tracksEl));
      $$('tr', tbody).forEach((tr) => tr.classList.toggle('is-active', tr.dataset.track === id));
      swap(stage, video, url(track.file));
      paintTime();
    }

    function selectClip(id) {
      clip = DATA.comparisons.find((c) => c.id === id) || DATA.comparisons[0];
      track = clip.tracks.find((t) => t.id === clip.defaultTrackId) || clip.tracks[0];
      const poster = posterFor(clipKey(clip.id));
      reset(stage, video, url(track.file), poster);
      press(clipsEl, $(`.opt[data-id="${clip.id}"]`, clipsEl));

      $$('.opt', tracksEl).forEach((b) => b.remove());
      clip.tracks.forEach((t) => {
        const b = el('button', 'opt');
        b.type = 'button';
        b.dataset.id = t.id;
        b.setAttribute('aria-pressed', String(t.id === track.id));
        if (t.highlight) b.classList.add('is-ours');
        b.append(el('span', 'opt-t', TRACK_NAMES[t.id] || t.provider));
        b.addEventListener('click', () => selectTrack(t.id));
        tracksEl.append(b);
      });
      syncThumb(tracksEl);
      renderTable();
      paintTime();
    }

    DATA.comparisons.forEach((c) => {
      const b = el('button', 'opt');
      b.type = 'button';
      b.dataset.id = c.id;
      b.setAttribute('aria-pressed', 'false');
      b.append(el('span', 'opt-t', CLIP_NAMES[clipKey(c.id)] || c.title), ' ', el('span', 'opt-d num', clock(c.sourceDurationS)));
      b.addEventListener('click', () => { if (c !== clip) selectClip(c.id); });
      clipsEl.append(b);
    });

    selectClip(clip.id);

    /* ---------- languages ---------- */
    const langsEl = $('[data-langs]');
    DATA.languages.forEach((l) => {
      const name = CLIP_NAMES[l.id] || l.title;
      const tile = el('article', 'tile');
      const media = el('div', 'tile-media');
      const v = el('video');
      v.playsInline = true;
      v.preload = 'none';
      v.poster = posterFor(l.id);
      const start = l.tracks[l.defaultIndex] || l.tracks[0];
      v.dataset.src = url(start.file);
      v.src = url(start.file);

      const play = el('button', 'tile-play');
      play.type = 'button';
      play.innerHTML = `<span class="glyph">${ICON.play}${ICON.pause}</span>`;
      play.addEventListener('click', () => toggle(v));
      const bar = el('div', 'tile-bar');
      bar.append(el('i'));
      const msg = el('p', 'stage-msg', 'This video could not load. Check your connection and press play again.');
      media.append(v, play, bar, msg);
      wire(tile, v, play, name);
      v.addEventListener('timeupdate', () => {
        if (isFinite(v.duration) && v.duration > 0) bar.style.setProperty('--p', (v.currentTime / v.duration) * 100 + '%');
      });

      const pills = el('div', 'pills seg');
      pills.setAttribute('role', 'group');
      pills.setAttribute('aria-label', name + ' language');
      pills.append(el('span', 'thumb'));
      l.tracks.forEach((t) => {
        const b = el('button', 'opt pill', t.code);
        b.type = 'button';
        b.title = t.lang;
        b.setAttribute('aria-label', t.lang);
        b.setAttribute('aria-pressed', String(t === start));
        b.addEventListener('click', () => { press(pills, b); swap(tile, v, url(t.file)); });
        pills.append(b);
      });

      const meta = el('div', 'tile-meta');
      meta.append(el('h3', 'tile-title', name));
      media.append(pills);
      tile.append(media, meta);
      langsEl.append(tile);
    });

    const ready = () => {
      syncAllThumbs();
      requestAnimationFrame(() => $$('.seg').forEach((g) => g.classList.add('is-ready')));
    };
    ready();
    window.addEventListener('resize', syncAllThumbs);
    window.addEventListener('load', syncAllThumbs);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(syncAllThumbs);
  }

  fetch('benchmarks.json')
    .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .then(boot)
    .catch((err) => console.error('Failed to load benchmarks.json:', err));
})();
