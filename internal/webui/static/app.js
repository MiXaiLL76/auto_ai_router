// The console's own script. Pages are rendered on the server and refreshed by
// htmx; this file only holds what cannot live there: the theme, the API key,
// a keyboard shortcut, local times and the "connection lost" note.
//
// Loaded in <head> without defer, so the theme is set before the first paint.
(function () {
  'use strict';

  var THEME_KEY = 'theme';
  var API_KEY = 'air:webui:api_key';
  var root = document.documentElement;

  // Storage can be unavailable (private mode, blocked cookies): the console
  // still works, it just forgets the setting.
  function read(store, key) {
    try { return store.getItem(key); } catch (e) { return null; }
  }
  function write(store, key, value) {
    try {
      if (value) store.setItem(key, value); else store.removeItem(key);
    } catch (e) { /* ignore */ }
  }

  // ── theme ────────────────────────────────────────────────────────────────
  // The saved choice wins; without one the system setting decides.
  function systemTheme() {
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }
  root.dataset.theme = read(localStorage, THEME_KEY) || systemTheme();

  function toggleTheme() {
    var next = root.dataset.theme === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    write(localStorage, THEME_KEY, next);
  }

  // ── API key ──────────────────────────────────────────────────────────────
  // Kept for this browser tab only and sent with every htmx request, so the
  // router shows what the key is allowed to see.
  function apiKey() {
    return read(sessionStorage, API_KEY) || '';
  }
  document.addEventListener('htmx:config:request', function (event) {
    var key = apiKey();
    if (key) event.detail.ctx.request.headers['Authorization'] = 'Bearer ' + key;
  });

  // ── refresh ──────────────────────────────────────────────────────────────
  // A live page has a form marked data-live; submitting it reloads the view.
  function refresh() {
    document.querySelectorAll('form[data-live]').forEach(function (form) {
      form.requestSubmit();
    });
  }

  // ── local times ──────────────────────────────────────────────────────────
  // The server writes times in UTC. <time data-local="time"> becomes a local
  // clock time; data-local="auto" adds the date unless it is today.
  function localiseTimes(scope) {
    scope.querySelectorAll('time[data-local]').forEach(function (el) {
      var date = new Date(el.dateTime);
      if (isNaN(date.getTime())) return;
      var clock = { hour: '2-digit', minute: '2-digit' };
      var text;
      if (el.dataset.local === 'time') {
        text = date.toLocaleTimeString();
      } else if (date.toDateString() === new Date().toDateString()) {
        text = date.toLocaleTimeString([], clock);
      } else {
        text = date.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
      }
      if (el.textContent !== text) el.textContent = text;
    });
  }

  // ── connection note ──────────────────────────────────────────────────────
  function setOffline(offline) {
    var note = document.getElementById('offline');
    if (note) note.hidden = !offline;
  }
  document.addEventListener('htmx:error', function () { setOffline(true); });
  document.addEventListener('htmx:after:swap', function () {
    setOffline(false);
    localiseTimes(document);
  });

  // ── wiring ───────────────────────────────────────────────────────────────
  document.addEventListener('click', function (event) {
    var control = event.target.closest('[data-action]');
    if (!control) return;
    if (control.dataset.action === 'toggle-theme') toggleTheme();
    if (control.dataset.action === 'clear-key') {
      write(sessionStorage, API_KEY, '');
      document.getElementById('api-key').value = '';
      refresh();
    }
  });

  document.addEventListener('submit', function (event) {
    if (event.target.id !== 'api-key-form') return;
    event.preventDefault();
    write(sessionStorage, API_KEY, document.getElementById('api-key').value.trim());
    refresh();
  });

  document.addEventListener('keydown', function (event) {
    if (event.key !== 'r' && event.key !== 'R') return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target.closest('input, textarea, select, [contenteditable]')) return;
    refresh();
  });

  document.addEventListener('DOMContentLoaded', function () {
    var input = document.getElementById('api-key');
    if (input) input.value = apiKey();
    localiseTimes(document);
  });
})();
