/* DubSync Studio showcase. Vanilla JS, no build step.
   Every clip, track, cost and runtime figure is read from ./benchmarks.json. */
(() => {
  'use strict';

  const FRAME = 1 / 25;
  const SKIP = 2;
  const RATES = [0.25, 0.5, 1, 1.25, 1.5, 2];

  const ICON = {
    play: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M4 2.2v11.6L13.5 8z"/></svg>',
    pause: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M3.5 2.5h3.2v11H3.5zM9.3 2.5h3.2v11H9.3z"/></svg>',
    sound: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M1.8 6h2.6L8 3v10L4.4 10H1.8z"/><path fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" d="M10.4 5.4a3.7 3.7 0 0 1 0 5.2M12.3 3.6a6.3 6.3 0 0 1 0 8.8"/></svg>',
    muted: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M1.8 6h2.6L8 3v10L4.4 10H1.8z"/><path fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" d="M10.6 6l4 4M14.6 6l-4 4"/></svg>',
    full: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.4" d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg>',
  };

  /* ---------- small helpers ---------- */

  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k === 'icon') el.innerHTML = ICON[v];
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
    return el;
  }

  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

  function usd(v) {
    if (!isNum(v)) return '—';
    const fine = v > 0 && v < 0.1 && Math.abs(v * 100 - Math.round(v * 100)) > 1e-6;
    return '$' + v.toFixed(fine ? 3 : 2);
  }
  function clock(s) {
    s = Math.max(0, Math.round(s || 0));
    return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
  }
  function timecode(s) {
    const t = Math.floor(Math.max(0, s || 0) * 10 + 1e-6);
    const m = Math.floor(t / 600);
    const r = t - m * 600;
    return m + ':' + String(Math.floor(r / 10)).padStart(2, '0') + '.' + (r % 10);
  }
  function runtime(s) {
    if (!isNum(s)) return '—';
    s = Math.round(s);
    const m = Math.floor(s / 60);
    return m ? `${m}m ${String(s % 60).padStart(2, '0')}s` : `${s}s`;
  }
  const seconds = (s) => (isNum(s) ? s.toFixed(2) + ' s' : '—');
  const times = (r) => (r >= 10 ? String(Math.round(r)) : r.toFixed(1).replace(/\.0$/, '')) + '×';
  function parseClock(str) {
    const m = /^(\d+):(\d{1,2})$/.exec(String(str || '').trim());
    return m ? Number(m[1]) * 60 + Number(m[2]) : 0;
  }
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  /* ---------- shared audio preferences ---------- */

  const prefs = { volume: 1, muted: false };
  try {
    const saved = JSON.parse(localStorage.getItem('dubsync:audio') || 'null');
    if (saved && isNum(saved.volume)) prefs.volume = clamp(saved.volume, 0, 1);
    if (saved && typeof saved.muted === 'boolean') prefs.muted = saved.muted;
  } catch (e) { /* storage unavailable */ }

  function setAudio(next) {
    Object.assign(prefs, next);
    try { localStorage.setItem('dubsync:audio', JSON.stringify(prefs)); } catch (e) { /* ignore */ }
    for (const p of players) p.applyAudio();
  }

  /* ---------- player registry: one clip plays at a time ---------- */

  const players = new Set();
  let current = null;

  function claim(player) {
    current = player;
    for (const p of players) if (p !== player) p.pause();
  }

  /* Seek a video and resolve once a frame at that position is decoded. */
  function seekTo(v, t) {
    return new Promise((resolve, reject) => {
      const events = ['seeked', 'loadeddata', 'canplay'];
      const off = () => {
        events.forEach((e) => v.removeEventListener(e, ready));
        v.removeEventListener('error', fail);
        v.removeEventListener('loadedmetadata', start);
      };
      const fail = () => { off(); reject(new Error('media error')); };
      const ready = () => { if (v.readyState >= 2 && !v.seeking) { off(); resolve(); } };
      const start = () => {
        const dur = Number.isFinite(v.duration) ? v.duration : 0;
        const target = Math.max(0, dur ? Math.min(t, dur - FRAME) : t);
        if (Math.abs(v.currentTime - target) > 0.001) {
          try { v.currentTime = target; } catch (e) { /* not seekable yet */ }
        }
        ready();
      };
      if (v.error) { reject(new Error('media error')); return; }
      events.forEach((e) => v.addEventListener(e, ready));
      v.addEventListener('error', fail);
      if (v.readyState >= 1) start(); else v.addEventListener('loadedmetadata', start);
    });
  }

  /* ---------- Player ----------
     One stage, one transport, several stacked <video> elements (one per track).
     Switching tracks keeps position, play state, volume, mute and speed. */

  class Player {
    constructor(o) {
      this.o = o;
      this.tracks = o.tracks.map((t, index) => ({ ...t, index, video: null, failed: false, unlocked: false }));
      this.active = this.tracks.find((t) => t.id === o.defaultId && t.ready) || this.tracks.find((t) => t.ready) || null;
      this.target = this.active;
      this.wantPlaying = false;
      this.started = false;
      this.frozen = false;
      this.scrubbing = false;
      this.token = 0;
      this.rate = 1;
      this.raf = 0;
      this.build();
      players.add(this);
      this.render();
    }

    build() {
      const o = this.o;
      this.hit = h('button', {
        class: 'stage-hit', type: 'button',
        onclick: () => this.toggle(),
        ondblclick: () => this.fullscreen(),
      }, h('span', { class: 'stage-big', icon: 'play' }));
      this.umd = h('div', { class: 'umd', 'aria-hidden': 'true' });
      this.flag = h('div', { class: 'stage-flag', role: 'status' });
      this.msg = h('div', { class: 'stage-msg', role: 'alert' });
      this.stage = h('div', { class: 'stage' }, this.hit, this.umd, this.flag, this.msg);

      this.scrub = h('input', {
        class: 'scrub', type: 'range', min: '0', max: '0', step: '0.01', value: '0', 'aria-label': 'Seek',
        oninput: () => this.seek(Number(this.scrub.value)),
        onpointerdown: () => { this.scrubbing = true; },
        onpointerup: () => { this.scrubbing = false; },
        onpointercancel: () => { this.scrubbing = false; },
        onchange: () => { this.scrubbing = false; },
      });
      this.playBtn = h('button', { class: 'tbtn', type: 'button', onclick: () => this.toggle() });
      this.timeEl = h('b', { text: '0:00.0' });
      this.durEl = h('span');
      this.muteBtn = h('button', { class: 'tbtn', type: 'button', onclick: () => this.toggleMute() });
      this.vol = h('input', {
        class: 'vol', type: 'range', min: '0', max: '1', step: '0.05', 'aria-label': 'Volume',
        oninput: () => { const v = Number(this.vol.value); setAudio({ volume: v, muted: v === 0 }); },
      });
      this.rateSel = h('select', {
        class: 'rate', 'aria-label': 'Playback speed',
        onchange: () => this.setRate(Number(this.rateSel.value)),
      }, RATES.map((r) => h('option', { value: String(r), text: r + '×', selected: r === 1 })));
      const canFullscreen = !!(document.fullscreenEnabled || HTMLVideoElement.prototype.webkitEnterFullscreen);
      this.fsBtn = canFullscreen
        ? h('button', { class: 'tbtn', type: 'button', icon: 'full', 'aria-label': 'Full screen', onclick: () => this.fullscreen() })
        : null;

      this.root = h('div', { class: 'player', 'data-state': 'idle' },
        this.stage,
        h('div', { class: 'transport' },
          this.scrub,
          h('div', { class: 'tbar' },
            this.playBtn,
            h('span', { class: 'tc' }, this.timeEl, ' / ', this.durEl),
            h('span', { class: 'tspace' }),
            this.muteBtn, this.vol, this.rateSel, this.fsBtn)));

      const mark = this.mark = () => { current = this; };
      this.root.addEventListener('pointerdown', mark);
      this.root.addEventListener('focusin', mark);

      const box = o.switcher;
      box.textContent = '';
      box.className = 'tracks ' + (o.variant === 'row' ? 'tracks--row' : 'tracks--list');
      box.setAttribute('role', 'group');
      box.setAttribute('aria-label', o.switcherLabel);
      box.addEventListener('pointerdown', mark);
      box.addEventListener('focusin', mark);
      for (const t of this.tracks) {
        t.statusEl = h('span', { class: 'track-status' });
        t.btn = h('button', {
          class: 'track' + (t.ours ? ' is-ours' : ''), type: 'button',
          'aria-pressed': 'false', 'aria-keyshortcuts': String(t.index + 1),
          onclick: () => this.select(t.id),
        },
          h('kbd', { class: 'track-key', 'aria-hidden': 'true', text: String(t.index + 1) }),
          h('span', { class: 'track-main' },
            h('span', { class: 'track-name', text: t.name }),
            t.sub ? h('span', { class: 'track-sub', text: t.sub }) : null),
          t.value ? h('span', { class: 'track-val', text: t.value }) : null,
          t.statusEl);
        box.append(t.btn);
      }

      o.mount.textContent = '';
      o.mount.append(this.root);
    }

    /* Create a track's <video> on demand. */
    ensure(t, preload) {
      if (!t || !t.ready || t.failed) return null;
      if (t.video) {
        if (preload === 'auto' && t.video.preload !== 'auto') t.video.preload = 'auto';
        return t.video;
      }
      const v = document.createElement('video');
      v.playsInline = true;
      v.setAttribute('playsinline', '');
      v.preload = preload;
      v.tabIndex = -1;
      v.volume = prefs.volume;
      v.muted = prefs.muted;
      const mine = () => t === this.active;
      v.addEventListener('loadedmetadata', () => { if (mine()) this.renderTime(); });
      v.addEventListener('durationchange', () => { if (mine()) this.renderTime(); });
      v.addEventListener('timeupdate', () => { if (mine() && !this.raf) this.renderTime(); });
      v.addEventListener('seeked', () => { if (mine()) { this.renderTime(); this.setFlag(''); } });
      v.addEventListener('waiting', () => { if (mine() && this.wantPlaying) this.setFlag('Buffering…'); });
      v.addEventListener('playing', () => { if (mine()) this.setFlag(''); });
      v.addEventListener('canplay', () => { if (mine()) this.setFlag(''); });
      v.addEventListener('play', () => {
        // Started from outside the transport (hardware media key, for example).
        if (mine() && !this.wantPlaying && !this.frozen) {
          this.wantPlaying = true; this.started = true; claim(this); this.render(); this.loop();
        }
      });
      v.addEventListener('pause', () => {
        // v.paused filters out stale events from pauses this player issued itself.
        if (mine() && this.wantPlaying && !this.frozen && !v.ended && v.paused) { this.wantPlaying = false; this.render(); }
      });
      v.addEventListener('ended', () => { if (mine()) { this.wantPlaying = false; this.render(); } });
      v.addEventListener('error', () => this.fail(t));
      v.src = t.url;
      t.video = v;
      if (t === this.active) v.classList.add('is-active');
      this.stage.insertBefore(v, this.hit);
      return v;
    }

    /* Load the default track's first frame; called when the player nears the viewport. */
    prime() { this.ensure(this.active, 'metadata'); }

    preloadSiblings() {
      for (const t of this.tracks) this.ensure(t, 'auto');
    }

    duration(t = this.active) {
      const v = t && t.video;
      if (v && Number.isFinite(v.duration) && v.duration > 0) return v.duration;
      return (t && t.durationS) || 0;
    }

    time() {
      const v = this.active && this.active.video;
      return v ? v.currentTime : 0;
    }

    play() {
      if (!this.active) return;
      claim(this);
      this.started = true;
      this.wantPlaying = true;
      const v = this.ensure(this.active, 'auto');
      this.preloadSiblings();
      if (!v) return;
      if (this.frozen) { this.render(); return; }
      const dur = this.duration();
      if (v.ended || (dur && v.currentTime >= dur - 0.05)) v.currentTime = 0;
      v.volume = prefs.volume;
      v.muted = prefs.muted;
      v.playbackRate = this.rate;
      const p = v.play();
      if (p) {
        p.catch((err) => {
          if (err && err.name === 'AbortError') return;
          if (this.active && this.active.video === v) { this.wantPlaying = false; this.render(); }
        });
      }
      this.render();
      this.loop();
    }

    pause() {
      if (!this.wantPlaying && !this.frozen) return;
      this.wantPlaying = false;
      const v = this.active && this.active.video;
      if (v) v.pause();
      this.render();
    }

    toggle() { if (this.wantPlaying) this.pause(); else this.play(); }

    seek(t) {
      const v = this.ensure(this.active, 'metadata');
      if (!v) return;
      const dur = this.duration();
      v.currentTime = clamp(t, 0, dur || t);
      this.renderTime();
    }
    seekBy(dt) { this.seek(this.time() + dt); }
    step(dir) { if (this.wantPlaying) this.pause(); this.seek(this.time() + dir * FRAME); }

    setRate(r) {
      this.rate = r;
      const v = this.active && this.active.video;
      if (v) v.playbackRate = r;
      this.rateSel.value = String(r);
    }

    toggleMute() { setAudio({ muted: !prefs.muted }); }

    applyAudio() {
      const v = this.active && this.active.video;
      if (v) { v.volume = prefs.volume; v.muted = prefs.muted; }
      this.renderAudio();
    }

    fullscreen() {
      const v = this.active && this.active.video;
      if (document.fullscreenElement) document.exitFullscreen();
      else if (this.root.requestFullscreen) this.root.requestFullscreen().catch(() => {});
      else if (v && v.webkitEnterFullscreen) v.webkitEnterFullscreen();
    }

    selectIndex(i) {
      const t = this.tracks[i];
      return t ? this.select(t.id) : false;
    }

    /* Switch to another track at the current position. */
    select(id) {
      const next = this.tracks.find((t) => t.id === id);
      if (!next || !next.ready || next.failed || next === this.target) return false;
      current = this;
      const token = ++this.token;
      this.target = next;
      if (this.o.onSelect) this.o.onSelect(next);

      if (next === this.active) {
        // Back to the track on screen before a pending switch finished.
        const v = next.video;
        if (this.frozen) {
          this.frozen = false;
          if (this.wantPlaying && v) { const p = v.play(); if (p) p.catch(() => {}); }
        }
        this.setFlag('');
        this.render();
        return true;
      }

      this.ensure(this.active, 'metadata');
      const b = this.ensure(next, 'auto');
      b.muted = true;
      if (this.wantPlaying && !next.unlocked) {
        // Called inside the click or key press, so browsers that require a user
        // gesture per element will let this one start later without one.
        next.unlocked = true;
        try { const p = b.play(); if (p) p.catch(() => {}); } catch (e) { /* ignore */ }
        b.pause();
      }
      this.render();
      this.swap(next, token).catch(() => this.fail(next));
      return true;
    }

    /* While playing: park the incoming video slightly ahead, wait for the outgoing
       one to reach that frame, then cut. Nothing freezes and no time is skipped.
       If the network is too slow for that, or the player is paused, hold the
       current frame, seek the incoming video to the same time and cut. */
    async swap(next, token) {
      const b = next.video;
      const stale = () => token !== this.token || next.failed || !this.active;
      let lead = 0.28;
      let tries = 0;
      for (let pass = 0; pass < 8; pass++) {
        const a = this.active.video;
        const live = this.wantPlaying && !this.frozen && !a.paused && !a.ended;
        if (live && tries < 3) {
          const ahead = lead * (a.playbackRate || 1);
          const aim = a.currentTime + ahead;
          const end = this.duration(next);
          if (!end || aim < end - 0.1) {
            await seekTo(b, aim);
            if (stale()) return;
            const verdict = await this.align(a, b, token, ahead);
            if (verdict === 'stale') return;
            if (verdict === 'cut') { this.commit(next); return; }
            tries++;
            lead = Math.min(2, lead * 2);
            continue;
          }
        }
        if (this.wantPlaying && !a.paused) { this.frozen = true; a.pause(); }
        const timer = setTimeout(() => { if (!stale()) this.setFlag('Buffering…'); }, 180);
        try { await seekTo(b, a.currentTime); } finally { clearTimeout(timer); }
        if (stale()) return;
        // The position may have moved while waiting (scrub, or play pressed).
        const end = this.duration(next);
        const want = end ? Math.min(a.currentTime, end - FRAME) : a.currentTime;
        if (Math.abs(want - b.currentTime) <= 0.05) break;
      }
      this.commit(next);
    }

    align(a, b, token, ahead) {
      return new Promise((resolve) => {
        const tick = () => {
          if (token !== this.token) return resolve('stale');
          if (!this.wantPlaying || this.frozen || a.paused || a.ended) return resolve('retry');
          const gap = b.currentTime - a.currentTime;
          if (gap > ahead + 0.75) return resolve('retry');
          if (gap <= 0.03) return resolve(gap < -0.06 ? 'retry' : 'cut');
          requestAnimationFrame(tick);
        };
        tick();
      });
    }

    commit(next) {
      const prev = this.active;
      const b = next.video;
      const dur = this.duration(next);
      if (this.wantPlaying && dur && b.currentTime >= dur - 0.06) this.wantPlaying = false;
      b.volume = prefs.volume;
      b.muted = prefs.muted;
      b.playbackRate = this.rate;
      this.active = next;
      this.frozen = false;
      b.classList.add('is-active');
      if (this.wantPlaying) {
        const p = b.play();
        if (p) {
          p.catch((err) => {
            if (err && err.name === 'AbortError') return;
            if (this.active === next) { this.wantPlaying = false; this.render(); }
          });
        }
      }
      if (prev && prev !== next && prev.video) {
        prev.video.classList.remove('is-active');
        prev.video.pause();
      }
      this.setFlag('');
      this.render();
      if (this.wantPlaying) this.loop();
    }

    /* A track's file would not load: disable it and fall back. */
    fail(t) {
      if (t.failed) return;
      t.failed = true;
      const dead = t.video;
      t.video = null;
      if (dead) { dead.pause(); dead.remove(); }
      if (this.active === t) {
        this.token++;
        this.wantPlaying = false;
        this.frozen = false;
        const usable = this.tracks.filter((x) => x.ready && !x.failed);
        const alt = usable.find((x) => x.ours) || usable[0] || null;
        this.active = this.target = alt;
        if (alt) {
          this.ensure(alt, 'metadata').classList.add('is-active');
          if (this.o.onSelect) this.o.onSelect(alt);
        } else {
          this.msg.textContent = 'This clip did not load. Check your connection, then reload the page.';
        }
      } else if (this.target === t) {
        this.token++;
        this.target = this.active;
        if (this.frozen) {
          this.frozen = false;
          const v = this.active && this.active.video;
          if (this.wantPlaying && v) { const p = v.play(); if (p) p.catch(() => {}); }
        }
        if (this.o.onSelect && this.active) this.o.onSelect(this.active);
      }
      this.setFlag('');
      this.render();
    }

    setFlag(text) { if (this.flag.textContent !== text) this.flag.textContent = text; }

    loop() {
      if (this.raf) return;
      const step = () => {
        this.raf = 0;
        this.renderTime();
        if (this.wantPlaying) this.raf = requestAnimationFrame(step);
      };
      this.raf = requestAnimationFrame(step);
    }

    renderTime() {
      const dur = this.duration();
      const t = Math.min(this.time(), dur || Infinity);
      if (Number(this.scrub.max) !== dur) this.scrub.max = String(dur);
      if (!this.scrubbing) this.scrub.value = String(t);
      this.scrub.style.setProperty('--p', (dur ? (t / dur) * 100 : 0) + '%');
      this.scrub.setAttribute('aria-valuetext', `${timecode(t)} of ${timecode(dur)}`);
      const now = timecode(t);
      if (this.timeEl.textContent !== now) this.timeEl.textContent = now;
      const total = timecode(dur);
      if (this.durEl.textContent !== total) this.durEl.textContent = total;
    }

    renderAudio() {
      const silent = prefs.muted || prefs.volume === 0;
      this.muteBtn.innerHTML = silent ? ICON.muted : ICON.sound;
      this.muteBtn.setAttribute('aria-label', silent ? 'Unmute' : 'Mute');
      const level = prefs.muted ? 0 : prefs.volume;
      this.vol.value = String(level);
      this.vol.style.setProperty('--p', level * 100 + '%');
    }

    render() {
      const playing = this.wantPlaying;
      this.root.dataset.state = !this.started ? 'idle' : playing ? 'playing' : 'paused';
      this.playBtn.innerHTML = playing ? ICON.pause : ICON.play;
      const verb = playing ? 'Pause' : 'Play';
      this.playBtn.setAttribute('aria-label', verb);
      this.hit.setAttribute('aria-label', `${verb} ${this.o.title}`);
      this.hit.disabled = !this.active;
      const shown = this.target || this.active;
      this.umd.textContent = '';
      if (shown) this.umd.append(h('span', { text: String(shown.index + 1) }), h('span', { text: shown.label }));
      for (const t of this.tracks) {
        const off = !t.ready || t.failed;
        t.btn.disabled = off;
        t.btn.classList.toggle('is-off', off);
        t.btn.setAttribute('aria-pressed', String(t === this.target));
        t.statusEl.textContent = t.failed ? 'Unavailable' : !t.ready ? 'Rendering…' : '';
      }
      this.renderAudio();
      this.renderTime();
    }

    visible() {
      const r = this.root.getBoundingClientRect();
      return r.bottom > 0 && r.top < window.innerHeight;
    }

    destroy() {
      this.token++;
      this.wantPlaying = false;
      if (this.raf) cancelAnimationFrame(this.raf);
      for (const t of this.tracks) {
        if (!t.video) continue;
        t.failed = true; // silences the events fired by unloading
        t.video.pause();
        t.video.removeAttribute('src');
        t.video.load();
        t.video.remove();
        t.video = null;
      }
      this.o.switcher.removeEventListener('pointerdown', this.mark);
      this.o.switcher.removeEventListener('focusin', this.mark);
      players.delete(this);
      if (current === this) current = null;
      this.root.remove();
    }
  }

  /* ---------- keyboard ---------- */

  function playerFor(el) {
    for (const p of players) if (p.root.contains(el) || p.o.switcher.contains(el)) return p;
    return null;
  }

  function mostVisible() {
    let best = null;
    let bestArea = 0;
    for (const p of players) {
      const r = p.root.getBoundingClientRect();
      const area = Math.max(0, Math.min(r.bottom, window.innerHeight) - Math.max(r.top, 0));
      if (area > bestArea) { best = p; bestArea = area; }
    }
    return best;
  }

  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    const el = e.target;
    const tag = el && el.tagName;
    if (!tag) return;
    const range = tag === 'INPUT' && el.type === 'range';
    if (tag === 'TEXTAREA' || tag === 'SELECT' || (tag === 'INPUT' && !range) || el.isContentEditable) return;

    const k = e.key;
    const own = playerFor(el) || (current && current.visible() ? current : null);
    if (k === ' ') {
      // Space only belongs to a player the visitor has already used; otherwise it scrolls.
      if (!own || tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY') return;
      own.toggle();
      e.preventDefault();
      return;
    }
    const p = own || mostVisible();
    if (!p) return;
    if (k >= '1' && k <= '9') {
      if (p.selectIndex(Number(k) - 1)) e.preventDefault();
      return;
    }
    switch (k) {
      case 'k': case 'K': p.toggle(); break;
      case 'ArrowLeft': if (range) return; p.seekBy(-SKIP); break;
      case 'ArrowRight': if (range) return; p.seekBy(SKIP); break;
      case ',': p.step(-1); break;
      case '.': p.step(1); break;
      case 'm': case 'M': p.toggleMute(); break;
      case 'f': case 'F': p.fullscreen(); break;
      default: return;
    }
    e.preventDefault();
  });

  /* Load a player's first frame only once it is near the viewport. */
  const primer = 'IntersectionObserver' in window
    ? new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        primer.unobserve(entry.target);
        const p = playerFor(entry.target);
        if (p) p.prime();
      }
    }, { rootMargin: '400px 0px' })
    : null;
  function watch(player) { if (primer) primer.observe(player.root); else player.prime(); }

  /* ---------- Section: compare against paid setups ---------- */

  const isSource = (t) => t.id === 'original' || (!t.highlight && t.costUsd === 0 && t.runtimeS == null);
  const isReady = (t) => t.ready !== false && !!t.file;

  function buildCompare(root, data, cdn) {
    const clips = data.comparisons || [];
    if (!clips.length) { root.textContent = ''; return; }

    const tabs = h('div', { class: 'clips', role: 'group', 'aria-label': 'Clip' });
    const sub = h('p', { class: 'clip-sub' });
    const mount = h('div', { class: 'bench-player' });
    const switcher = h('div');
    const verdicts = h('div', { class: 'verdicts' });
    const ledger = h('div', { class: 'ledger-wrap' });
    const keyCount = h('kbd');
    const key = (...caps) => caps.map((c) => h('kbd', { text: c }));
    const keys = h('ul', { class: 'keys', 'aria-label': 'Keyboard shortcuts' },
      h('li', null, h('kbd', { text: '1' }), '–', keyCount, ' switch track'),
      h('li', null, key('Space'), ' play or pause'),
      h('li', null, key('←', '→'), ' skip 2 s'),
      h('li', null, key(',', '.'), ' step one frame'),
      h('li', null, key('M'), ' mute'),
      h('li', null, key('F'), ' full screen'));
    root.textContent = '';
    root.append(tabs, sub,
      h('div', { class: 'bench' }, mount, h('div', { class: 'bench-side' }, switcher, keys)),
      verdicts, ledger);

    const measured = data.generatedAt ? new Date(data.generatedAt) : null;
    const measuredText = measured && !Number.isNaN(measured.getTime())
      ? measured.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
      : '';

    let player = null;
    let wantedId = null;
    const tabButtons = clips.map((clip, i) => h('button', {
      class: 'clip', type: 'button', 'aria-pressed': 'false', onclick: () => show(i),
    }, clip.title, h('small', { text: clock(clip.sourceDurationS) })));
    tabs.append(...tabButtons);

    function show(index) {
      const clip = clips[index];
      tabButtons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === index)));
      sub.textContent = [clip.subtitle, clip.license ? `Footage: ${clip.license}` : ''].filter(Boolean).join(' · ');
      if (player) player.destroy();

      const rows = clip.tracks || [];
      keyCount.textContent = String(rows.length);
      const ours = rows.find((t) => t.highlight) || null;
      // Two rows can share a provider; tell them apart by the part of the tier that differs.
      const fullName = (t) => {
        const twins = rows.filter((r) => r.provider === t.provider && r !== t);
        if (!twins.length || !t.tier) return t.provider;
        const words = String(t.tier).split(' ');
        let shared = words.length;
        for (const twin of twins) {
          const other = String(twin.tier || '').split(' ');
          let i = 0;
          while (i < words.length && words[i] === other[i]) i++;
          shared = Math.min(shared, i);
        }
        const rest = words.slice(shared).join(' ');
        return `${t.provider} ${rest || t.tier}`;
      };

      // Cost relative to ours: measured clip costs when both exist, per-minute rates otherwise.
      const ratio = (t) => {
        if (!ours || t === ours || isSource(t)) return null;
        if (isNum(t.costUsd) && isNum(ours.costUsd) && ours.costUsd > 0) return t.costUsd / ours.costUsd;
        if (isNum(t.costPerMinUsd) && isNum(ours.costPerMinUsd) && ours.costPerMinUsd > 0) return t.costPerMinUsd / ours.costPerMinUsd;
        return null;
      };
      const drift = (t) => (isNum(t.durationS) && isNum(clip.sourceDurationS) ? t.durationS - clip.sourceDurationS : null);
      const driftText = (d) => `${Math.abs(d).toFixed(2)} s ${d > 0 ? 'longer' : 'shorter'}`;

      /* verdicts */
      verdicts.textContent = '';
      const verdictFor = new Map();
      for (const t of rows) {
        const box = h('div', { class: 'verdict' });
        if (t === ours) {
          const rivals = rows.filter((r) => r !== ours && !isSource(r));
          const done = rivals.filter((r) => isReady(r) && ratio(r) != null);
          if (done.length) {
            box.append(h('ul', { class: 'deltas' }, done.map((r) =>
              h('li', null, h('b', { text: times(ratio(r)) }), h('span', { text: `cheaper than ${fullName(r)}` })))));
          }
          const waiting = rivals.filter((r) => !isReady(r)).length;
          if (waiting) {
            box.append(h('p', { class: 'note', text: `${waiting} paid ${waiting === 1 ? 'run is' : 'runs are'} still rendering. ${waiting === 1 ? 'Its row fills' : 'Their rows fill'} in when the measurement lands.` }));
          }
        } else if (!isSource(t) && isReady(t)) {
          const r = ratio(t);
          if (r != null && ours) {
            box.append(h('ul', { class: 'deltas' },
              h('li', null, h('b', { text: times(r) }), h('span', { text: `the cost of ${ours.provider}` }))));
          }
          const d = drift(t);
          if (d != null && Math.abs(d) >= 0.02) {
            box.append(h('p', { class: 'flag', text: `Output is ${driftText(d)} than the ${seconds(clip.sourceDurationS)} source.` }));
          }
        }
        if (t.notes) box.append(h('p', { class: 'note', text: t.notes }));
        verdictFor.set(t.id, box);
        verdicts.append(box);
      }

      /* ledger */
      const rates = rows.map((t) => t.costPerMinUsd).filter((v) => isNum(v) && v > 0);
      const maxRate = rates.length ? Math.max(...rates) : 0;
      const rowFor = new Map();
      const body = h('tbody');
      for (const t of rows) {
        const ready = isReady(t);
        const source = isSource(t);
        const r = ratio(t);
        const d = drift(t);
        const pick = h('button', { class: 'pick', type: 'button', text: t.provider, disabled: !ready, onclick: () => player && player.select(t.id) });

        const costCell = h('td', { 'data-label': 'Clip cost' });
        if (source) costCell.append('—');
        else if (isNum(t.costUsd)) costCell.append(h('span', { class: 'num', text: usd(t.costUsd) }));
        else costCell.append('—');

        const rateCell = h('td', { 'data-label': 'Per video minute' });
        if (source || !isNum(t.costPerMinUsd)) rateCell.append('—');
        else if (ready) rateCell.append(h('span', { class: 'num', text: usd(t.costPerMinUsd) }));
        else rateCell.append(h('span', { class: 'est', text: usd(t.costPerMinUsd) }), h('span', { class: 'sub', text: 'expected' }));

        const barCell = h('td', { class: 'col-bar', 'data-label': ours ? `Cost against ${ours.provider}` : 'Relative cost' });
        if (!source && isNum(t.costPerMinUsd) && maxRate) {
          const fill = h('span', { class: 'bar-fill' + (ready ? '' : ' is-est') });
          fill.style.width = clamp((t.costPerMinUsd / maxRate) * 100, 0, 100) + '%';
          barCell.append(h('div', { class: 'bar' },
            h('span', { class: 'bar-track' }, fill),
            h('span', { class: 'bar-x', text: t === ours ? '1×' : r != null ? times(r) : '' })));
        } else {
          barCell.append('—');
        }

        const runCell = h('td', { 'data-label': 'Turnaround' });
        if (isNum(t.runtimeS)) {
          runCell.append(h('span', { class: 'num', text: runtime(t.runtimeS) }));
          if (isNum(clip.sourceDurationS) && clip.sourceDurationS > 0) {
            runCell.append(h('span', { class: 'sub', text: `${(t.runtimeS / clip.sourceDurationS).toFixed(1)}× clip length` }));
          }
        } else {
          runCell.append('—');
        }

        const lenCell = h('td', { 'data-label': 'Output length' });
        if (isNum(t.durationS) && (ready || source)) {
          lenCell.append(h('span', { class: 'num', text: seconds(t.durationS) }));
          if (source) lenCell.append(h('span', { class: 'sub', text: 'source' }));
          else if (d != null && Math.abs(d) >= 0.02) lenCell.append(h('span', { class: 'sub warn', text: `${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(2)} s drift` }));
          else lenCell.append(h('span', { class: 'sub', text: 'matches source' }));
        } else {
          lenCell.append('—');
        }

        for (const cell of [costCell, rateCell, barCell, runCell, lenCell]) {
          if (cell.textContent === '—') cell.classList.add('is-empty');
        }
        const tr = h('tr', { class: [ready ? 'is-pickable' : 'is-pending', t === ours ? 'is-ours' : ''].join(' ').trim() },
          h('td', null, pick,
            ready ? null : h('span', { class: 'tag', text: 'Rendering…' }),
            t.tier ? h('span', { class: 'tier', text: t.released && !source ? `${t.tier}, released ${t.released}` : t.tier }) : null,
            t.notes ? h('span', { class: 'row-note', text: t.notes }) : null),
          costCell, rateCell, barCell, runCell, lenCell);
        if (ready) tr.addEventListener('click', (e) => { if (e.target !== pick && player) player.select(t.id); });
        rowFor.set(t.id, tr);
        body.append(tr);
      }
      ledger.textContent = '';
      ledger.append(
        h('div', { class: 'ledger-head' },
          h('h3', { text: 'Measured cost and runtime' }),
          h('p', { text: [clip.title, measuredText ? `measured ${measuredText}` : '', 'costs in US dollars'].filter(Boolean).join(', ') })),
        h('table', { class: 'ledger' },
          h('thead', null, h('tr', null,
            h('th', { scope: 'col', text: 'Provider' }),
            h('th', { scope: 'col', text: 'Clip cost' }),
            h('th', { scope: 'col', text: 'Per video minute' }),
            h('th', { scope: 'col', class: 'col-bar', text: ours ? `Cost against ${ours.provider}` : 'Relative cost' }),
            h('th', { scope: 'col', text: 'Turnaround' }),
            h('th', { scope: 'col', text: 'Output length' }))),
          body));

      const onSelect = (track) => {
        wantedId = track.id;
        for (const [id, el] of verdictFor) el.classList.toggle('is-on', id === track.id);
        for (const [id, el] of rowFor) el.classList.toggle('is-active', id === track.id);
      };

      const keep = rows.find((t) => t.id === wantedId && isReady(t));
      player = new Player({
        mount, switcher,
        variant: 'list',
        switcherLabel: `Provider for ${clip.title}`,
        title: clip.title,
        defaultId: keep ? keep.id : clip.defaultTrackId,
        onSelect,
        tracks: rows.map((t) => ({
          id: t.id,
          name: t.provider,
          sub: t.tier,
          label: fullName(t),
          ours: !!t.highlight,
          url: `${cdn}/${t.file}`,
          ready: isReady(t),
          durationS: isNum(t.durationS) ? t.durationS : clip.sourceDurationS,
          value: !isSource(t) && isReady(t) && isNum(t.costUsd) ? usd(t.costUsd) : '',
        })),
      });
      if (player.active) onSelect(player.active);
      player.prime();
    }

    show(0);
  }

  /* ---------- Section: explore different languages ---------- */

  function splitMeta(meta) {
    const parts = String(meta || '').split(' · ').map((s) => s.trim()).filter(Boolean);
    const credit = parts.length > 1 ? parts.pop() : '';
    return { desc: parts.join(' · '), credit };
  }

  function buildLanguages(root, data, cdn) {
    const anchor = root.querySelector('.run');
    root.querySelectorAll('.loading').forEach((el) => el.remove());
    for (const clip of data.languages || []) {
      const mount = h('div');
      const switcher = h('div');
      const { desc, credit } = splitMeta(clip.meta);
      const card = h('article', { class: 'reel' },
        h('div', { class: 'reel-head' },
          h('h3', { text: clip.title }),
          clip.durationLabel ? h('span', { class: 'reel-dur', text: clip.durationLabel }) : null),
        mount, switcher,
        desc ? h('p', { class: 'reel-desc', text: desc }) : null,
        credit ? h('p', { class: 'credit', text: `Footage: ${credit}` }) : null);
      root.insertBefore(card, anchor);
      const tracks = (clip.tracks || []).map((t, i) => ({
        id: String(i),
        name: t.lang,
        sub: '',
        label: t.lang,
        url: `${cdn}/${t.file}`,
        ready: isReady(t),
        durationS: parseClock(clip.durationLabel),
      }));
      const player = new Player({
        mount, switcher,
        variant: 'row',
        switcherLabel: `Language for ${clip.title}`,
        title: clip.title,
        defaultId: String(isNum(clip.defaultIndex) ? clip.defaultIndex : 0),
        tracks,
      });
      watch(player);
    }
  }

  /* ---------- hero, footer, theme ---------- */

  function bindSummary(data) {
    const s = data.summary || {};
    const set = (key, text) => {
      const el = document.querySelector(`[data-sum="${key}"]`);
      if (el && text) el.textContent = text;
    };
    set('hardware', s.hardware);
    if (isNum(s.dubsyncSelfHostedPerMinUsd)) set('rented', `${usd(s.dubsyncSelfHostedPerMinUsd)} per video minute`);
    if (isNum(s.dubsyncOwnGpuPerMinUsd)) set('own', `${usd(s.dubsyncOwnGpuPerMinUsd)} per video minute`);
    if (isNum(s.dubsyncWarmMinPerMin)) set('warm', `${s.dubsyncWarmMinPerMin} min per video minute`);

    const when = data.generatedAt ? new Date(data.generatedAt) : null;
    const foot = document.getElementById('foot-measured');
    if (foot && when && !Number.isNaN(when.getTime())) {
      const date = when.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
      foot.textContent = `Figures measured ${date}${s.hardware ? ` on ${s.hardware}` : ''}.`;
    }

    const list = document.getElementById('foot-credits');
    if (list) {
      const seen = new Map();
      for (const c of data.comparisons || []) if (c.license) seen.set(c.title, c.license);
      for (const c of data.languages || []) {
        const { credit } = splitMeta(c.meta);
        if (credit && !seen.has(c.title)) seen.set(c.title, credit);
      }
      list.textContent = '';
      for (const [title, license] of seen) list.append(h('li', { text: `${title}: ${license}` }));
    }
  }

  function initLanes() {
    const lanes = [...document.querySelectorAll('.lane')];
    if (!lanes.length) return;
    const timers = [];
    const set = (i) => lanes.forEach((lane, j) => {
      lane.classList.toggle('is-on', i === j);
      lane.querySelector('.lane-code').setAttribute('aria-pressed', String(i === j));
    });
    lanes.forEach((lane, i) => lane.querySelector('.lane-code').addEventListener('click', () => {
      timers.forEach(clearTimeout);
      set(i);
    }));
    // One pass through the three languages on load, then rest on English.
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      [1, 2, 0].forEach((i, n) => timers.push(setTimeout(() => set(i), 1500 + n * 1150)));
    }
  }

  function initTheme() {
    const btn = document.getElementById('theme-toggle');
    if (!btn) return;
    const rootEl = document.documentElement;
    const paint = () => {
      const light = rootEl.dataset.theme === 'light';
      btn.textContent = light ? 'Dark' : 'Light';
      btn.setAttribute('aria-label', light ? 'Switch to the dark theme' : 'Switch to the light theme');
    };
    btn.addEventListener('click', () => {
      rootEl.dataset.theme = rootEl.dataset.theme === 'light' ? 'dark' : 'light';
      try { localStorage.setItem('dubsync:theme', rootEl.dataset.theme); } catch (e) { /* ignore */ }
      paint();
    });
    paint();
  }

  function showLoadError(err) {
    const local = location.protocol === 'file:';
    const box = () => {
      const p = h('p', { class: 'load-error' }, 'The clip data in benchmarks.json did not load. ');
      if (local) p.append('Browsers block it on file:// pages. Serve this folder instead, for example with ', h('code', { text: 'python3 -m http.server' }), ', then reload.');
      else p.append('Reload the page to try again.');
      return p;
    };
    const compare = document.getElementById('compare-root');
    if (compare) { compare.textContent = ''; compare.append(box()); }
    document.querySelectorAll('#languages-root .loading').forEach((el) => el.replaceWith(box()));
    if (window.console) console.error('benchmarks.json failed to load:', err);
  }

  async function init() {
    initTheme();
    initLanes();
    let data;
    try {
      const res = await fetch('./benchmarks.json', { cache: 'no-cache' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (err) {
      showLoadError(err);
      return;
    }
    const cdn = String(data.cdnBase || '').replace(/\/+$/, '');
    bindSummary(data);
    buildCompare(document.getElementById('compare-root'), data, cdn);
    buildLanguages(document.getElementById('languages-root'), data, cdn);
  }

  // Handle for manual inspection in the console.
  window.dubsync = { players, prefs };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
