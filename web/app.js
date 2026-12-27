// SecureDoc AI — app.js
// Kết nối trực tiếp Frontend SecureDoc AI (Trang chủ + Live Audit Canvas) với Backend FastAPI

(function() {
  'use strict';

  // Tự động đính kèm Supabase JWT Bearer Token / thông tin User cho mọi API nội bộ
  const _nativeFetch = window.fetch.bind(window);
  function isTokenUsable(token) {
    if (!token) return false;
    try {
      const decodeFn = window.decodeJwtPayloadSafe;
      let payload = null;
      if (typeof decodeFn === 'function') {
        payload = decodeFn(token);
      } else {
        const parts = token.split('.');
        if (parts.length < 2) return false;
        let b64 = parts[1].replace(/-/g, '+').replace(/_/g, '/');
        while (b64.length % 4 !== 0) b64 += '=';
        payload = JSON.parse(atob(b64));
      }
      if (!payload) return false;
      if (typeof payload.exp === 'number' && (payload.exp * 1000) < Date.now()) {
        return false;
      }
      return true;
    } catch (e) {
      return false;
    }
  }

  function getOrCreateGuestId() {
    const STORAGE_KEY = 'securedoc_guest_id';
    try {
      let gid = localStorage.getItem(STORAGE_KEY) || '';
      if (/^guest_[a-f0-9]{16}$/.test(gid)) return gid;
      const bytes = new Uint8Array(8);
      if (window.crypto && window.crypto.getRandomValues) {
        window.crypto.getRandomValues(bytes);
      } else {
        for (let i = 0; i < 8; i++) bytes[i] = Math.floor(Math.random() * 256);
      }
      gid = 'guest_' + Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
      localStorage.setItem(STORAGE_KEY, gid);
      return gid;
    } catch (e) {
      return 'guest_' + Math.random().toString(16).slice(2, 18).padEnd(16, '0');
    }
  }

  // Tự động gia hạn Supabase JWT bằng refresh_token trước khi hết hạn 1 giờ (tránh rơi về X-User-Email làm tách lịch sử/mất quyền Admin)
  let _refreshTokenPromise = null;
  async function refreshSupabaseTokenIfNeeded(force = false) {
    const refreshTok = localStorage.getItem('securedoc_refresh_token');
    if (!refreshTok) return false;
    const curTok = localStorage.getItem('securedoc_access_token');
    if (!force && curTok && isTokenUsable(curTok)) {
      try {
        const decodeFn = window.decodeJwtPayloadSafe;
        const p = typeof decodeFn === 'function' ? decodeFn(curTok) : null;
        if (p && typeof p.exp === 'number' && (p.exp * 1000) > (Date.now() + 5 * 60 * 1000)) {
          return true;
        }
      } catch (e) {
        return true;
      }
    }
    if (_refreshTokenPromise) return _refreshTokenPromise;
    _refreshTokenPromise = (async () => {
      try {
        const cfgRes = await _nativeFetch('/api/auth/config');
        if (!cfgRes.ok) return false;
        const cfg = await cfgRes.json();
        if (!cfg || !cfg.supabase_url || !cfg.supabase_anon_key) return false;
        const sbRes = await _nativeFetch(`${cfg.supabase_url}/auth/v1/token?grant_type=refresh_token`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'apikey': cfg.supabase_anon_key,
          },
          body: JSON.stringify({ refresh_token: refreshTok }),
        });
        if (!sbRes.ok) {
          if (sbRes.status === 400 || sbRes.status === 401) {
            localStorage.removeItem('securedoc_refresh_token');
          }
          return false;
        }
        const data = await sbRes.json();
        if (data && data.access_token) {
          localStorage.setItem('securedoc_access_token', data.access_token);
          if (data.refresh_token) localStorage.setItem('securedoc_refresh_token', data.refresh_token);
          return true;
        }
      } catch (e) {}
      return false;
    })().finally(() => { _refreshTokenPromise = null; });
    return _refreshTokenPromise;
  }

  function getAuthHeaders(extra = {}) {
    const headers = Object.assign({}, extra);
    let token = localStorage.getItem('securedoc_access_token');
    if (token && !isTokenUsable(token)) {
      localStorage.removeItem('securedoc_access_token');
      token = null;
    }
    if (token) {
      headers['Authorization'] = `Bearer ${token}`;
    } else {
      let hasLocalEmail = false;
      try {
        const rawUser = localStorage.getItem('securedoc_user');
        if (rawUser) {
          const u = JSON.parse(rawUser);
          if (u && u.email && u.email.includes('@')) {
            headers['X-User-Email'] = encodeURIComponent(u.email);
            hasLocalEmail = true;
          }
          if (u && u.name && hasLocalEmail) headers['X-User-Name'] = encodeURIComponent(u.name);
        }
      } catch (e) {}
      if (!hasLocalEmail) {
        headers['X-Guest-Id'] = getOrCreateGuestId();
      }
    }
    return headers;
  }

  function fetch(url, options = {}) {
    if (typeof url === 'string' && url.startsWith('/api/')) {
      const nextOpts = Object.assign({}, options);
      const hdrs = getAuthHeaders(options.headers || {});
      // Với khách chưa đăng nhập dùng model BYOK: đính kèm key qua HTTPS header cho từng lượt (không lưu DB)
      if (!isUserAuthenticated && typeof selectedModel === 'string' && selectedModel.startsWith('byok:')) {
        const kid = selectedModel.slice(5);
        const rec = workspaceKeysCache.find(k => k.id === kid);
        if (rec && rec.raw_key) {
          hdrs['X-BYOK-Api-Key'] = rec.raw_key;
          hdrs['X-BYOK-Model'] = rec.model_id || '';
          if (rec.base_url) hdrs['X-BYOK-Base-Url'] = rec.base_url;
        }
      }
      nextOpts.headers = hdrs;
      return _nativeFetch(url, nextOpts);
    }
    return _nativeFetch(url, options);
  }

  let currentSessionId = null;
  const ACTIVE_SESSION_STORAGE_KEY = 'securedoc_active_sid';
  function setActiveSessionId(sid) {
    currentSessionId = sid || null;
    try {
      if (currentSessionId) {
        sessionStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, currentSessionId);
      } else {
        sessionStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
      }
    } catch (e) {}
  }
  let selectedModel = 'gemini-3.5-flash-lite';
  let defaultModelsCache = [];
  let workspaceKeysCache = [];
  let workspaceAgentsCache = [];
  let isUserAuthenticated = false;

  const GUEST_KEYS_STORAGE = 'securedoc_guest_byok_keys_v1';
  const GUEST_AGENTS_STORAGE = 'securedoc_guest_agents_v1';

  function loadGuestKeys() {
    try {
      const parsed = JSON.parse(localStorage.getItem(GUEST_KEYS_STORAGE) || '[]');
      return Array.isArray(parsed) ? parsed : [];
    } catch (e) { return []; }
  }
  function saveGuestKeys(list) {
    try { localStorage.setItem(GUEST_KEYS_STORAGE, JSON.stringify(list || [])); } catch (e) {}
  }
  function loadGuestAgents() {
    try {
      const parsed = JSON.parse(localStorage.getItem(GUEST_AGENTS_STORAGE) || '[]');
      return Array.isArray(parsed) ? parsed : [];
    } catch (e) { return []; }
  }
  function saveGuestAgents(list) {
    try { localStorage.setItem(GUEST_AGENTS_STORAGE, JSON.stringify(list || [])); } catch (e) {}
  }
  function getGuestActiveAgentPrompt() {
    if (isUserAuthenticated) return '';
    const active = workspaceAgentsCache.filter(a => a && a.enabled && a.content);
    if (!active.length) return '';
    return active.map(a => `[AGENT / SKILL: ${a.name}]\n${String(a.content).slice(0, 5000)}`).join('\n\n').slice(0, 14000);
  }
  const partyRoleSelect = document.getElementById('audit-party-role');
  const homePartyRoleSelect = document.getElementById('home-party-role');
  const ROLE_LABELS = {
    neutral: 'Trung lập',
    party_a: 'Bên A',
    party_b: 'Bên B',
    employee: 'Người lao động',
  };

  function closeAllRoleMenus() {
    document.querySelectorAll('[data-role-dropdown].is-open').forEach(dd => {
      dd.classList.remove('is-open');
      const btn = dd.querySelector('.role-trigger');
      if (btn) btn.setAttribute('aria-expanded', 'false');
    });
  }

  function setPartyRole(role) {
    const validRole = ROLE_LABELS[role] ? role : 'neutral';
    [partyRoleSelect, homePartyRoleSelect].filter(Boolean).forEach(el => { el.value = validRole; });
    const homeLbl = document.getElementById('home-role-label');
    const auditLbl = document.getElementById('audit-role-label');
    if (homeLbl) homeLbl.textContent = ROLE_LABELS[validRole];
    if (auditLbl) auditLbl.textContent = ROLE_LABELS[validRole];
    document.querySelectorAll('.role-option[data-role-value]').forEach(opt => {
      const active = opt.dataset.roleValue === validRole;
      opt.classList.toggle('is-active', active);
      opt.setAttribute('aria-selected', active ? 'true' : 'false');
    });
  }

  document.querySelectorAll('[data-role-dropdown]').forEach(dd => {
    const trigger = dd.querySelector('.role-trigger');
    if (trigger) {
      trigger.addEventListener('click', (e) => {
        e.stopPropagation();
        const willOpen = !dd.classList.contains('is-open');
        closeAllRoleMenus();
        document.querySelectorAll('.model-dropdown-menu').forEach(m => { m.style.display = 'none'; });
        if (willOpen) {
          dd.classList.add('is-open');
          trigger.setAttribute('aria-expanded', 'true');
        }
      });
    }
    dd.querySelectorAll('.role-option[data-role-value]').forEach(opt => {
      opt.addEventListener('click', (e) => {
        e.stopPropagation();
        setPartyRole(opt.dataset.roleValue);
        closeAllRoleMenus();
      });
    });
  });

  document.addEventListener('click', (e) => {
    if (!e.target.closest('[data-role-dropdown]')) closeAllRoleMenus();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeAllRoleMenus();
      if (typeof closeAllMenus === 'function') closeAllMenus();
    }
  });
  setPartyRole('neutral');
  let piiGuardEnabled = true;
  let sessionsCache = [];

  // ================= 1. DOM REFERENCES =================
  const globalFileInput = document.getElementById('global-file-input');

  // Home elements
  const homeTextarea = document.getElementById('q');
  const homeSendBtn = document.getElementById('home-send-btn');
  const homeAttachBtn = document.getElementById('home-attach-btn');
  const homePiiBtn = document.getElementById('home-pii-btn');
  const homePiiLabel = document.getElementById('home-pii-label');
  const homeModelBtn = document.getElementById('home-model-btn');
  const homeModelLabel = document.getElementById('home-model-label');
  const homeModelMenu = document.getElementById('home-model-menu');
  const homePinnedList = document.getElementById('home-pinned-list');
  const auditPinnedList = document.getElementById('audit-pinned-list');
  const homeHistoryList = document.getElementById('home-history-list');
  const histCountBadge = document.getElementById('hist-count-badge');
  const btnClearHistory = document.getElementById('btn-clear-history');
  const btnHomeNew = document.getElementById('btn-home-new');
  const btnCloseHomeSide = document.getElementById('btn-close-home-side');

  // Audit elements
  const auditDocName = document.getElementById('audit-doc-name');
  const auditModelBtn = document.getElementById('audit-model-btn');
  const auditModelLabel = document.getElementById('audit-model-label');
  const auditModelMenu = document.getElementById('audit-model-menu');
  const btnAuditNew = document.getElementById('btn-audit-new');
  const btnToggleAuditSide = document.getElementById('btn-toggle-audit-side');
  const auditFirstUserMsg = document.getElementById('audit-first-user-msg');
  const auditPiiCard = document.getElementById('audit-pii-card');
  const auditPiiSummary = document.getElementById('audit-pii-summary');
  const auditPiiTokens = document.getElementById('audit-pii-tokens');
  const auditExecSummary = document.getElementById('audit-exec-summary');
  const countHigh = document.getElementById('count-high');
  const countMed = document.getElementById('count-med');
  const countLow = document.getElementById('count-low');
  const auditRecText = document.getElementById('audit-rec-text');
  const auditCursor = document.getElementById('audit-cursor');
  const auditExtraMessages = document.getElementById('audit-extra-messages');
  const auditInput = document.getElementById('audit-input');
  const auditSendBtn = document.getElementById('audit-send-btn');
  const auditAttachBtn = document.getElementById('audit-attach-btn');

  // Live Audit Canvas elements
  const btnExportDocx = document.getElementById('btn-export-docx');
  const auditGaugeCircle = document.getElementById('audit-gauge-circle');
  const auditGaugeScore = document.getElementById('audit-gauge-score');
  const auditRiskDesc = document.getElementById('audit-risk-desc');
  const auditRiskSub = document.getElementById('audit-risk-sub');
  const auditClauseRows = document.getElementById('audit-clause-rows');
  const auditQuoteTitle = document.getElementById('audit-quote-title');
  const auditQuoteBody = document.getElementById('audit-quote-body');
  const auditRedlineBody = document.getElementById('audit-redline-body');

  // Scenario Matrix elements
  const scenarioAggressiveText = document.getElementById('scenario-aggressive-text');
  const scenarioBalancedText = document.getElementById('scenario-balanced-text');
  const scenarioConservativeText = document.getElementById('scenario-conservative-text');

  // NotebookLM Studio elements
  const studioBriefingList = document.getElementById('studio-briefing-list');
  const studioTimelineList = document.getElementById('studio-timeline-list');
  const studioMissingList = document.getElementById('studio-missing-list');
  const studioFaqList = document.getElementById('studio-faq-list');

  // ================= 2. MODEL SELECTION (DEFAULT + YOUR MODELS BYOK) =================
  function _cleanDefaultModelTitle(m) {
    const raw = String((m && (m.label || m.id)) || '').replace(/^✦\s*/, '');
    return raw
      .replace(/\s*\(Fast\)/i, '')
      .replace(/\s*\(Google Cloud\)/i, '')
      .replace(/\s*\(NVIDIA NIM\)/i, '')
      .replace(/\s*\(Free\)/i, '')
      .replace(/\s*\(Local On-Prem\)/i, '')
      .trim();
  }

  function getDisplayLabelForModelId(modelId) {
    if (typeof modelId === 'string' && modelId.startsWith('byok:')) {
      const kid = modelId.slice(5);
      const rec = workspaceKeysCache.find(k => k.id === kid);
      if (rec) return rec.model_id;
    }
    const chosen = defaultModelsCache.find(m => m.id === modelId);
    return chosen ? _cleanDefaultModelTitle(chosen) : String(modelId || 'Gemini 3.5 Flash Lite');
  }

  function renderAllModelMenus() {
    const models = defaultModelsCache || [];
    const byokList = workspaceKeysCache || [];

    // Nếu model BYOK đang chọn vừa bị xóa thì tự quay về model mặc định
    if (typeof selectedModel === 'string' && selectedModel.startsWith('byok:')) {
      const kid = selectedModel.slice(5);
      if (!byokList.some(k => k.id === kid) && models.length) {
        const fallback = models.find(m => m.available !== false) || models[0];
        selectedModel = fallback.id;
      }
    }

    const curTitle = getDisplayLabelForModelId(selectedModel);
    if (homeModelLabel) homeModelLabel.textContent = curTitle;
    if (auditModelLabel) auditModelLabel.textContent = curTitle;

    const renderMenu = (menuEl) => {
      if (!menuEl) return;
      const defaultHtml = models.map(m => {
        const cleanTitle = _cleanDefaultModelTitle(m);
        const tierLabel = m.provider === 'ollama' ? 'Local' : 'Free';
        return `
          <div class="dropdown-item model-menu-item ${m.id === selectedModel ? 'active' : ''} ${m.available === false ? 'disabled' : ''}" style="${m.available === false ? 'opacity:.45;cursor:not-allowed;' : ''}" data-model="${escapeHtml(m.id)}" aria-disabled="${m.available === false}">
            <span class="model-menu-item-left"><span class="model-menu-spark" aria-hidden="true">✦</span><span class="model-menu-item-name">${escapeHtml(cleanTitle)}</span></span>
            <span class="model-menu-tier">${tierLabel}</span>
          </div>
        `;
      }).join('');

      const byokHtml = byokList.length
        ? `
          <div class="model-menu-sep"></div>
          <div class="model-menu-group-lbl">Your Models (BYOK)</div>
          ${byokList.map(k => {
            const bid = `byok:${k.id}`;
            return `
              <div class="dropdown-item model-menu-item model-menu-byok-row ${bid === selectedModel ? 'active' : ''}" data-model="${escapeHtml(bid)}" title="${escapeHtml(k.provider.toUpperCase())} · ${escapeHtml(k.key_masked || '')}">
                <span class="model-menu-item-left"><span class="model-menu-spark" aria-hidden="true">✦</span><span class="model-menu-item-name model-menu-item-name--mono">${escapeHtml(k.model_id)}</span></span>
                <span class="model-menu-byok-dot" aria-hidden="true"></span>
              </div>
            `;
          }).join('')}
        `
        : '';

      const footerHtml = `
        <div class="model-menu-sep"></div>
        <button type="button" class="model-menu-connect-btn" data-open-ws-keys="1">+ Connect API Key…</button>
      `;

      menuEl.innerHTML = `<div class="model-menu-group-lbl">Default Models</div>${defaultHtml}${byokHtml}${footerHtml}`;

      menuEl.querySelectorAll('.dropdown-item[data-model]').forEach(el => {
        el.addEventListener('click', (e) => {
          e.stopPropagation();
          if (el.getAttribute('aria-disabled') === 'true') return;
          selectedModel = el.dataset.model;
          const title = getDisplayLabelForModelId(selectedModel);
          if (homeModelLabel) homeModelLabel.textContent = title;
          if (auditModelLabel) auditModelLabel.textContent = title;
          document.querySelectorAll('.model-dropdown-menu .dropdown-item').forEach(it => {
            it.classList.toggle('active', it.dataset.model === selectedModel);
          });
          closeAllMenus();
        });
      });

      const connectBtn = menuEl.querySelector('[data-open-ws-keys]');
      if (connectBtn) {
        connectBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          closeAllMenus();
          if (typeof openWorkspaceSettingsModal === 'function') openWorkspaceSettingsModal('keys');
        });
      }
    };

    renderMenu(homeModelMenu);
    renderMenu(auditModelMenu);
  }

  async function initModels() {
    try {
      const res = await fetch('/api/models');
      const models = await res.json();
      if (!Array.isArray(models) || !models.length) return;
      defaultModelsCache = models;
      const def = models.find(m => m.available !== false) || models[0];
      if (!selectedModel || (!selectedModel.startsWith('byok:') && !models.some(m => m.id === selectedModel))) {
        selectedModel = def.id;
      }
      renderAllModelMenus();
    } catch (e) {
      console.warn('Cannot load models:', e);
    }
  }

  function toggleDropdown(btn, menu) {
    if (!btn || !menu) return;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const isShow = menu.classList.contains('show');
      closeAllMenus();
      if (!isShow) menu.classList.add('show');
    });
  }

  function closeAllMenus() {
    if (homeModelMenu) homeModelMenu.classList.remove('show');
    if (auditModelMenu) auditModelMenu.classList.remove('show');
  }

  toggleDropdown(homeModelBtn, homeModelMenu);
  toggleDropdown(auditModelBtn, auditModelMenu);
  document.addEventListener('click', closeAllMenus);

  // ================= 3. SESSIONS & HISTORY =================
  async function loadSessions() {
    try {
      const res = await fetch('/api/sessions');
      if (!res.ok) return;
      sessionsCache = await res.json();
      renderSidebar();
    } catch (e) {
      console.warn('Cannot load sessions:', e);
    }
  }

  const SESSION_META_STORAGE_KEY = 'securedoc_session_meta_v1';
  const sessionCtxMenu = document.getElementById('session-context-menu');
  const wsDialog = document.getElementById('workspace-action-dialog');
  const wsDialogForm = document.getElementById('ws-dialog-form');
  const wsDialogTitle = document.getElementById('ws-dialog-title');
  const wsDialogLabel = document.getElementById('ws-dialog-label');
  const wsDialogFieldIcon = document.getElementById('ws-dialog-field-icon');
  const wsDialogInput = document.getElementById('ws-dialog-input');
  const wsDialogTip = document.getElementById('ws-dialog-tip');
  const wsDialogSubmit = document.getElementById('ws-dialog-submit');
  const wsDialogClose = document.getElementById('ws-dialog-close');
  const wsDialogCancel = document.getElementById('ws-dialog-cancel');
  let activeMenuSessionId = null;
  let wsDialogSubmitHandler = null;

  function openWorkspaceActionModal({ mode = 'create-project', initialValue = '', onSubmit }) {
    if (!wsDialog || !wsDialogInput) return;
    const isRename = mode === 'rename';
    if (wsDialogTitle) wsDialogTitle.textContent = isRename ? 'Rename Session' : 'Create Folder';
    if (wsDialogLabel) wsDialogLabel.textContent = isRename ? 'New title' : 'Folder name';
    if (wsDialogInput) {
      wsDialogInput.value = initialValue || '';
      wsDialogInput.placeholder = isRename ? 'Enter a new session title…' : 'e.g. Q4 Office Lease Contracts';
    }
    if (wsDialogFieldIcon) {
      wsDialogFieldIcon.innerHTML = isRename
        ? `<svg viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>`
        : `<svg viewBox="0 0 24 24"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>`;
    }
    if (wsDialogTip) wsDialogTip.hidden = isRename;
    if (wsDialogSubmit) {
      wsDialogSubmit.textContent = isRename ? 'Save' : 'Create Folder';
      wsDialogSubmit.disabled = !(wsDialogInput.value || '').trim();
    }
    wsDialogSubmitHandler = onSubmit || null;
    if (!wsDialog.open) wsDialog.showModal();
    wsDialogInput.focus();
    wsDialogInput.select();
  }

  if (wsDialogInput && wsDialogSubmit) {
    wsDialogInput.addEventListener('input', () => {
      wsDialogSubmit.disabled = !wsDialogInput.value.trim();
    });
  }
  if (wsDialogClose && wsDialog) wsDialogClose.addEventListener('click', () => wsDialog.close());
  if (wsDialogCancel && wsDialog) wsDialogCancel.addEventListener('click', () => wsDialog.close());
  if (wsDialogForm && wsDialog) {
    wsDialogForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const val = (wsDialogInput ? wsDialogInput.value : '').trim();
      if (!val) return;
      const fn = wsDialogSubmitHandler;
      wsDialogSubmitHandler = null;
      wsDialog.close();
      if (typeof fn === 'function') await fn(val);
    });
  }
  if (wsDialog && !('closedBy' in HTMLDialogElement.prototype)) {
    const isOutWs = (e) => {
      const r = wsDialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let wsDownOut = false;
    wsDialog.addEventListener('pointerdown', (e) => { wsDownOut = isOutWs(e); });
    wsDialog.addEventListener('pointerup', (e) => { if (wsDownOut && isOutWs(e)) wsDialog.close(); });
  }

  function loadLocalSessionMeta() {
    try {
      const raw = localStorage.getItem(SESSION_META_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : {};
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch (e) {
      return {};
    }
  }

  function saveLocalSessionMeta(metaMap) {
    try {
      localStorage.setItem(SESSION_META_STORAGE_KEY, JSON.stringify(metaMap || {}));
    } catch (e) {}
  }

  function getEffectiveSessionMeta(s) {
    const localMap = loadLocalSessionMeta();
    const local = localMap[s.id] || {};
    const pinned = (typeof local.pinned === 'boolean') ? local.pinned : Boolean(s.pinned);
    const project = (typeof local.project === 'string') ? local.project : (s.project || '');
    return { pinned, project };
  }

  async function mutateSessionMeta(sid, patch) {
    const localMap = loadLocalSessionMeta();
    const prev = localMap[sid] || {};
    const next = Object.assign({}, prev);
    if (typeof patch.pinned === 'boolean') next.pinned = patch.pinned;
    if (typeof patch.project === 'string') next.project = patch.project;
    localMap[sid] = next;
    saveLocalSessionMeta(localMap);

    const target = sessionsCache.find(x => x.id === sid);
    if (target) {
      if (typeof patch.title === 'string' && patch.title.trim()) target.title = patch.title.trim();
      if (typeof patch.pinned === 'boolean') target.pinned = patch.pinned;
      if (typeof patch.project === 'string') target.project = patch.project;
    }
    renderSidebar();

    try {
      await fetch(`/api/sessions/${encodeURIComponent(sid)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
    } catch (e) {}
  }

  async function deleteSingleSession(sid) {
    if (!confirm('Xóa cuộc trò chuyện này khỏi lịch sử?')) return;
    try {
      await fetch('/api/sessions/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: [sid] }),
      });
      const localMap = loadLocalSessionMeta();
      delete localMap[sid];
      saveLocalSessionMeta(localMap);
      if (currentSessionId === sid) {
        setActiveSessionId(null);
        window.location.hash = 'home';
      }
      await loadSessions();
    } catch (e) {}
  }

  function closeSessionContextMenu() {
    if (sessionCtxMenu) {
      sessionCtxMenu.hidden = true;
      sessionCtxMenu.innerHTML = '';
    }
    activeMenuSessionId = null;
    document.querySelectorAll('.side-chat-row.is-menu-open').forEach(r => r.classList.remove('is-menu-open'));
  }

  function openSessionContextMenu(sid, triggerBtn) {
    if (!sessionCtxMenu || !triggerBtn) return;
    const s = sessionsCache.find(x => x.id === sid);
    if (!s) return;

    if (activeMenuSessionId === sid && !sessionCtxMenu.hidden) {
      closeSessionContextMenu();
      return;
    }
    closeSessionContextMenu();
    activeMenuSessionId = sid;
    const rowEl = triggerBtn.closest('.side-chat-row');
    if (rowEl) rowEl.classList.add('is-menu-open');

    const { pinned, project } = getEffectiveSessionMeta(s);
    const existingProjects = Array.from(
      new Set(
        sessionsCache
          .map(item => getEffectiveSessionMeta(item).project)
          .filter(Boolean)
      )
    ).sort();

    const pinSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg>`;
    const renameSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>`;
    const folderSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>`;
    const folderPlusSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 10v6M9 13h6"/><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>`;
    const trashSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>`;
    const chevSvg = `<svg class="session-ctx-chevron" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 18l6-6-6-6"/></svg>`;

    const projectOptionsHtml = [
      `<button type="button" class="session-ctx-item" data-act="new-project">${folderPlusSvg}<span>New Folder</span></button>`,
      ...existingProjects.map(pName => `
        <button type="button" class="session-ctx-item" data-act="move-project" data-proj="${escapeHtml(pName)}">
          ${folderSvg}<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(pName)}${pName === project ? ' ✓' : ''}</span>
        </button>
      `),
      ...(project ? [`<div class="session-ctx-sep"></div><button type="button" class="session-ctx-item" data-act="remove-project"><span>Remove from Folder</span></button>`] : []),
    ].join('');

    sessionCtxMenu.innerHTML = `
      <button type="button" class="session-ctx-item" data-act="pin">${pinSvg}<span>${pinned ? 'Unpin' : 'Pin'}</span></button>
      <button type="button" class="session-ctx-item" data-act="rename">${renameSvg}<span>Rename</span></button>
      <div class="session-ctx-sub">
        <button type="button" class="session-ctx-item" data-act="toggle-sub">${folderSvg}<span>Move to Folder</span>${chevSvg}</button>
        <div class="session-ctx-submenu">${projectOptionsHtml}</div>
      </div>
      <div class="session-ctx-sep"></div>
      <button type="button" class="session-ctx-item is-danger" data-act="delete">${trashSvg}<span>Delete</span></button>
    `;

    sessionCtxMenu.hidden = false;
    const rect = triggerBtn.getBoundingClientRect();
    const menuW = sessionCtxMenu.offsetWidth || 220;
    const menuH = sessionCtxMenu.offsetHeight || 190;
    let left = Math.min(rect.right + 8, window.innerWidth - menuW - 12);
    let top = Math.min(rect.top, window.innerHeight - menuH - 12);
    if (left < 12) left = 12;
    if (top < 12) top = 12;
    sessionCtxMenu.style.left = `${left}px`;
    sessionCtxMenu.style.top = `${top}px`;

    sessionCtxMenu.querySelectorAll('.session-ctx-item').forEach(item => {
      item.addEventListener('click', async (ev) => {
        ev.stopPropagation();
        const act = item.dataset.act;
        if (act === 'toggle-sub') {
          const subWrap = item.closest('.session-ctx-sub');
          if (subWrap) subWrap.classList.toggle('is-open');
          return;
        }
        closeSessionContextMenu();
        if (act === 'pin') {
          await mutateSessionMeta(sid, { pinned: !pinned });
        } else if (act === 'rename') {
          openWorkspaceActionModal({
            mode: 'rename',
            initialValue: s.title || s.file_name || '',
            onSubmit: async (nextTitle) => {
              await mutateSessionMeta(sid, { title: nextTitle });
            },
          });
        } else if (act === 'new-project') {
          openWorkspaceActionModal({
            mode: 'create-project',
            initialValue: '',
            onSubmit: async (projName) => {
              await mutateSessionMeta(sid, { project: projName });
            },
          });
        } else if (act === 'move-project') {
          const pName = item.dataset.proj || '';
          if (pName) await mutateSessionMeta(sid, { project: pName });
        } else if (act === 'remove-project') {
          await mutateSessionMeta(sid, { project: '' });
        } else if (act === 'delete') {
          await deleteSingleSession(sid);
        }
      });
    });
  }

  document.addEventListener('click', (e) => {
    if (sessionCtxMenu && !sessionCtxMenu.hidden && !e.target.closest('#session-context-menu') && !e.target.closest('.side-row-more-btn')) {
      closeSessionContextMenu();
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeSessionContextMenu();
  });

  // Cho phép thu gọn/mở rộng mục Pinned và Dự án trên sidebar
  document.querySelectorAll('.side-group-toggle').forEach(btn => {
    btn.addEventListener('click', () => {
      const grp = btn.closest('.side-group');
      if (!grp) return;
      const collapsed = grp.classList.toggle('is-collapsed');
      btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    });
  });

  function buildSidebarSessionRowHtml(s, showDot = false) {
    const title = s.title || s.file_name || 'Untitled session';
    const { pinned } = getEffectiveSessionMeta(s);
    const activeCls = s.id === currentSessionId ? 'is-active' : '';
    const dotHtml = showDot ? `<span class="side-chat-dot" aria-hidden="true"></span>` : '';
    const pinIcon = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg>`;
    const moreIcon = `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="12" r="1.5" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.5" fill="currentColor" stroke="none"/><circle cx="19" cy="12" r="1.5" fill="currentColor" stroke="none"/></svg>`;
    return `
      <div class="side-chat-row ${activeCls}" data-id="${escapeHtml(s.id)}">
        <button type="button" class="side-chat-open" title="${escapeHtml(title)}">
          ${dotHtml}
          <span class="side-chat-title">${escapeHtml(title)}</span>
        </button>
        <span class="side-chat-actions">
          <button type="button" class="side-row-icon-btn side-row-pin-btn${pinned ? ' is-pinned' : ''}" data-pin-sid="${escapeHtml(s.id)}" title="${pinned ? 'Unpin' : 'Pin'}" aria-label="${pinned ? 'Unpin' : 'Pin'}">${pinIcon}</button>
          <button type="button" class="side-row-icon-btn side-row-more-btn" data-more-sid="${escapeHtml(s.id)}" title="More options" aria-label="More options">${moreIcon}</button>
        </span>
      </div>
    `;
  }

  function bindSidebarSessionRows(container) {
    if (!container) return;
    container.querySelectorAll('.side-chat-row[data-id]').forEach(row => {
      const sid = row.dataset.id;
      const openBtn = row.querySelector('.side-chat-open');
      const pinBtn = row.querySelector('.side-row-pin-btn');
      const moreBtn = row.querySelector('.side-row-more-btn');
      if (openBtn) openBtn.addEventListener('click', () => openSession(sid));
      if (pinBtn) {
        pinBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          const s = sessionsCache.find(x => x.id === sid);
          if (!s) return;
          const { pinned } = getEffectiveSessionMeta(s);
          mutateSessionMeta(sid, { pinned: !pinned });
        });
      }
      if (moreBtn) {
        moreBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          openSessionContextMenu(sid, moreBtn);
        });
      }
    });
  }

  function renderSidebar() {
    const pinnedSessions = [];
    const projectMap = new Map();
    const recentSessions = [];

    sessionsCache.forEach(s => {
      const { pinned, project } = getEffectiveSessionMeta(s);
      if (pinned) pinnedSessions.push(s);
      if (project) {
        if (!projectMap.has(project)) projectMap.set(project, []);
        projectMap.get(project).push(s);
      }
      if (!pinned && !project) {
        recentSessions.push(s);
      }
    });

    const folderIcon = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>`;

    const populateSidebarInstance = (prefix) => {
      const pinSec = document.getElementById(`${prefix}-pinned-section`);
      const pinList = document.getElementById(`${prefix}-pinned-list`);
      const projSec = document.getElementById(`${prefix}-projects-section`);
      const projList = document.getElementById(`${prefix}-projects-list`);
      const recList = document.getElementById(prefix === 'home' ? 'home-recent-list' : 'audit-history-list');

      // 1. Pinned: chỉ hiện khi có ít nhất 1 mục được người dùng chủ động ghim
      if (pinSec && pinList) {
        if (pinnedSessions.length > 0) {
          pinSec.hidden = false;
          pinList.innerHTML = pinnedSessions.map(s => buildSidebarSessionRowHtml(s, true)).join('');
          bindSidebarSessionRows(pinList);
        } else {
          pinSec.hidden = true;
          pinList.innerHTML = '';
        }
      }

      // 2. Folders
      if (projSec && projList) {
        projSec.hidden = false;
        if (projectMap.size > 0) {
          projList.innerHTML = Array.from(projectMap.entries()).map(([projName, items]) => `
            <div class="side-proj-folder">
              <div class="side-proj-head">${folderIcon}<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(projName)}</span></div>
              <div class="side-proj-items">${items.map(s => buildSidebarSessionRowHtml(s, false)).join('')}</div>
            </div>
          `).join('');
          bindSidebarSessionRows(projList);
        } else {
          projList.innerHTML = `<div class="side-empty-hint">No folders yet</div>`;
        }
      }

      // 3. Recent
      if (recList) {
        if (recentSessions.length > 0) {
          recList.innerHTML = recentSessions.slice(0, 20).map(s => buildSidebarSessionRowHtml(s, false)).join('');
          bindSidebarSessionRows(recList);
        } else if (sessionsCache.length > 0) {
          recList.innerHTML = `<div class="side-empty-hint">All sessions organized.</div>`;
        } else {
          recList.innerHTML = `<div class="side-empty-hint">No recent sessions.</div>`;
        }
      }
    };

    populateSidebarInstance('home');
    populateSidebarInstance('audit');

    // 2. History List (with checkboxes on Home right panel)
    if (homeHistoryList) {
      if (histCountBadge) {
        histCountBadge.textContent = `${sessionsCache.length}/50`;
      }

      if (sessionsCache.length) {
        homeHistoryList.innerHTML = sessionsCache.slice(0, 12).map(s => {
          const title = s.title || s.file_name || 'Cuộc trò chuyện';
          let sub = 'Hội thoại pháp lý';
          if (s.audit && s.audit.risk_counts && s.audit.risk_score !== undefined) {
            sub = `Audit Risk · ${s.audit.risk_counts.high || 0} rủi ro cao, điểm ${s.audit.risk_score || 0}/100`;
          } else if (s.messages && s.messages.length > 0) {
            const lastMsg = s.messages[s.messages.length - 1];
            sub = (lastMsg.content || '').slice(0, 46) + ((lastMsg.content || '').length > 46 ? '…' : '');
          }

          return `
            <div class="hi ${s.id === currentSessionId ? 's52' : ''}" data-id="${s.id}" role="button" tabindex="0">
              <input type="checkbox" class="hist-checkbox" data-id="${s.id}" aria-label="Chọn">
              <div class="hist-text-wrap" style="flex:1;min-width:0;cursor:pointer;">
                <b style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:block;">${escapeHtml(title)}</b>
                <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:block;">${escapeHtml(sub)}</span>
              </div>
            </div>
          `;
        }).join('');

        homeHistoryList.querySelectorAll('.hi[data-id]').forEach(row => {
          row.addEventListener('click', (e) => {
            if (e.target && e.target.closest('.hist-checkbox')) return;
            e.preventDefault();
            e.stopPropagation();
            const sid = row.dataset.id;
            if (sid) openSession(sid);
          });
          row.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              const sid = row.dataset.id;
              if (sid) openSession(sid);
            }
          });
        });
      } else {
        homeHistoryList.innerHTML = `<div style="font-size:12.5px;color:#64748B;text-align:center;padding:28px 14px;line-height:1.55;">Chưa có lịch sử thẩm định.<br>Tải hợp đồng lên hoặc bắt đầu trò chuyện!</div>`;
      }
    }

    if (typeof renderMobileDrawerHistory === 'function') {
      renderMobileDrawerHistory();
    }
  }

  async function openSession(sid) {
    try {
      const res = await fetch(`/api/sessions/${sid}`);
      if (!res.ok) return false;
      const s = await res.json();
      setActiveSessionId(s.id);
      applySessionToViews(s);
      renderSidebar();
      window.location.hash = 'audit';
      return true;
    } catch (e) {
      console.warn('Cannot open session:', e);
      return false;
    }
  }

  function setAuditChatOnlyMode(isChatOnly) {
    const auditView = document.getElementById('audit');
    if (auditView) auditView.classList.toggle('is-chat-only', Boolean(isChatOnly));
    if (auditInput) {
      auditInput.placeholder = isChatOnly
        ? 'Hỏi tiếp về pháp luật, hoặc bấm 📎 đính kèm hợp đồng để thẩm định…'
        : 'Hỏi sâu hơn về Điều 5…';
    }
    if (isChatOnly) {
      const daEl = document.getElementById('audit-devils-advocate');
      const ctEl = document.getElementById('audit-contradictions');
      if (daEl) daEl.style.display = 'none';
      if (ctEl) ctEl.style.display = 'none';
    }
  }

  function applySessionToViews(s) {
    const docTitle = s.file_name || s.title || 'Cuộc trò chuyện mới';
    const audit = s.audit || {};
    const hasAuditData = Boolean(s.audit && (s.audit.risk_score !== undefined || (s.audit.clauses && s.audit.clauses.length)));
    setAuditChatOnlyMode(!hasAuditData);
    const score = audit.risk_score ?? 0;
    const counts = audit.risk_counts || { high: 0, medium: 0, low: 0 };

    // Document Name and retained negotiation lens
    if (auditDocName) auditDocName.textContent = docTitle;
    if (audit.party_role) setPartyRole(audit.party_role);

    // First user message (hiển thị kèm thẻ 1 hoặc nhiều tệp/ảnh đính kèm chuẩn LLM)
    const firstUser = (s.messages || []).find(m => m.role === 'user');
    if (auditFirstUserMsg) {
      auditFirstUserMsg.style.display = '';
      if (firstUser && (firstUser.type === 'file' || (Array.isArray(firstUser.attachments) && firstUser.attachments.length) || s.file_name)) {
        const firstAtts = (Array.isArray(firstUser.attachments) && firstUser.attachments.length)
          ? firstUser.attachments
          : [{ file_name: firstUser.file_name || s.file_name, file_size: firstUser.file_size || s.file_size || '' }];
        auditFirstUserMsg.innerHTML = renderUserFileBubbleHtml(
          firstAtts,
          '',
          firstUser.content || ''
        );
      } else {
        auditFirstUserMsg.textContent = (firstUser && firstUser.content)
          ? firstUser.content
          : (s.title || 'Phiên hỏi đáp pháp lý');
      }
    }

    // PII Card (chỉ hiển thị gọn số lượng bảo vệ, ẩn toàn bộ tag [ID_1], [BANK_1]...)
    if (auditPiiCard) {
      if (s.pii && Object.keys(s.pii).length > 0) {
        const totalPii = Object.values(s.pii).reduce((a, b) => a + b, 0);
        if (auditPiiSummary) auditPiiSummary.textContent = `PII Guard đã ẩn ${totalPii} thông tin nhạy cảm`;
      } else {
        if (auditPiiSummary) auditPiiSummary.textContent = 'PII Guard đang bật';
      }
      if (auditPiiTokens) auditPiiTokens.innerHTML = '';
    }

    // Executive summary & counts
    const riskGridEl = document.querySelector('.view-audit .s74');
    const summaryHeadingEl = auditExecSummary?.parentElement?.querySelector('.h');
    const mainRegenBtn = document.getElementById('audit-main-regen-btn');
    if (riskGridEl) riskGridEl.style.display = hasAuditData ? '' : 'none';
    if (summaryHeadingEl) summaryHeadingEl.textContent = hasAuditData ? 'Executive Summary' : 'SecureDoc AI';
    if (mainRegenBtn) {
      mainRegenBtn.hidden = hasAuditData;
      mainRegenBtn.dataset.prompt = (firstUser && firstUser.content) ? firstUser.content : '';
    }

    if (auditExecSummary) {
      if (hasAuditData) {
        const rawExec = audit.executive_summary || (Array.isArray(audit.summary) ? audit.summary.join('\n') : (audit.summary || ''));
        auditExecSummary.innerHTML = sanitizeSafeHighlightHtml(rawExec);
      } else {
        const firstAi = (s.messages || []).find(m => m.role === 'assistant');
        const baseHtml = firstAi ? formatMarkdown(firstAi.content || '') : '';
        const upgradeBtnHtml = (s.file_name && s.is_contract === true)
          ? `<div><button type="button" class="btn-upgrade-canvas" data-upgrade-sid="${escapeHtml(s.id)}">⚡ Chấm điểm rủi ro toàn diện (Mở Live Audit Canvas)</button></div>`
          : '';
        auditExecSummary.innerHTML = baseHtml + upgradeBtnHtml;
      }
    }
    if (countHigh) countHigh.textContent = counts.high ?? 0;
    if (countMed) countMed.textContent = counts.medium ?? 0;
    if (countLow) countLow.textContent = counts.low ?? 0;
    if (auditRecText) {
      auditRecText.innerHTML = hasAuditData
        ? sanitizeSafeHighlightHtml(audit.recommendation || (audit.high_risk ? audit.high_risk.desc : ''))
        : '';
    }

    // Live Audit Canvas: Gauge circle
    const dashLength = Math.min(264, Math.max(0, Math.round((score / 100) * 264)));
    let riskDescText = 'Rủi ro pháp lý cao';
    let riskColor = '#C2410C';
    if (score >= 70) {
      riskDescText = 'Rủi ro pháp lý cao';
      riskColor = '#C2410C';
    } else if (score >= 45) {
      riskDescText = 'Rủi ro pháp lý trung bình';
      riskColor = '#D97706';
    } else {
      riskDescText = 'Rủi ro pháp lý thấp (An toàn)';
      riskColor = '#0B5A4E';
    }

    if (auditGaugeScore) auditGaugeScore.textContent = score;
    if (auditGaugeCircle) {
      auditGaugeCircle.setAttribute('stroke-dasharray', `${dashLength} 264`);
      auditGaugeCircle.setAttribute('stroke', riskColor);
    }
    if (auditRiskDesc) auditRiskDesc.textContent = riskDescText;
    if (auditRiskSub) {
      const reviewed = audit.clauses_reviewed || (audit.clauses ? audit.clauses.length : 16);
      auditRiskSub.textContent = `${reviewed} điều khoản được rà soát · cần sửa ${counts.high || 0} điều khoản trước khi ký`;
    }

    // Legal Citation & Clause Coverage Verification Bar
    const verifBar = document.getElementById('audit-verification-bar');
    if (verifBar) {
      const v = audit.verification;
      if (v) {
        verifBar.style.display = 'inline-flex';
        const isOk = v.status === 'verified';
        verifBar.style.background = isOk ? '#ECFDF5' : '#FFFBEB';
        verifBar.style.color = isOk ? '#065F46' : '#92400E';
        verifBar.style.border = isOk ? '1px solid #A7F3D0' : '1px solid #FDE68A';
        const covPart = v.extracted_clauses_count > 0
          ? `Phủ ${v.covered_clauses_count}/${v.extracted_clauses_count} điều khoản (${v.coverage_pct}%)`
          : `Đã rà ${v.covered_clauses_count} mục`;
        const quotePart = v.quote_verified ? 'Trích dẫn khớp bản gốc' : 'Cần rà lại trích dẫn';
        const ragPart = `Đối chiếu ${v.rag_laws_checked || 0} điều luật RAG`;
        verifBar.textContent = `${isOk ? '✓' : '⚠️'} ${covPart} · ${quotePart} · ${ragPart}`;
        verifBar.title = (v.warnings && v.warnings.length) ? v.warnings.join(' | ') : 'Đã xác minh độ phủ điều khoản & căn cứ pháp luật';
      } else {
        verifBar.style.display = 'none';
      }
    }

    // Clauses table (hiển thị kèm giải thích rủi ro pháp lý c.note thay vì bỏ ẩn)
    const clauses = audit.clauses || [];
    if (auditClauseRows) {
      if (clauses.length) {
        auditClauseRows.innerHTML = clauses.map(c => {
          let tagCls = 'lo';
          const st = (c.status || '').toLowerCase();
          if (st.includes('cao') || st.includes('high')) tagCls = 'hi';
          else if (st.includes('trung') || st.includes('med')) tagCls = 'md';

          const actionText = c.action || (tagCls === 'hi' ? 'Đề xuất sửa' : (tagCls === 'md' ? 'Cần xem xét' : 'Chấp nhận'));
          const actionCls = tagCls === 'hi' ? 's96' : 's72';
          const badgeIcon = c.verified_in_doc === false ? ' ⚠️' : '';
          const noteHtml = c.note ? `<span class="clause-note">${escapeHtml(c.note)}</span>` : '';
          return `
            <div class="row">
              <b>${escapeHtml(c.ref || '')}${badgeIcon}</b>
              <span class="clause-topic-cell">
                <span class="clause-topic-title">${escapeHtml(c.topic || '')}</span>
                ${noteHtml}
              </span>
              <span><span class="tag ${tagCls}">${escapeHtml(c.status || '')}</span></span>
              <span class="${actionCls}">${escapeHtml(actionText)}</span>
            </div>
          `;
        }).join('');
      } else {
        auditClauseRows.innerHTML = `<div style="padding:16px 14px;font-size:13px;color:#64748B;">Chưa có bảng điều khoản bóc tách cho tài liệu này.</div>`;
      }
    }

    // Quote (không để lộ dữ liệu demo phạt 30% giả nếu hợp đồng không có trích dẫn rủi ro)
    if (auditQuoteTitle) auditQuoteTitle.textContent = audit.quote_ref ? `Quote · ${audit.quote_ref}` : 'Quote · Trích dẫn trọng yếu';
    if (auditQuoteBody) {
      auditQuoteBody.innerHTML = audit.source_quote
        ? sanitizeSafeHighlightHtml(audit.source_quote)
        : '<span style="color:#64748B;">Chưa phát hiện trích dẫn rủi ro nghiêm trọng trong tài liệu này.</span>';
    }

    // Redline Diff (xóa sạch nội dung cũ nếu phiên không có redline + đồng bộ bản sao chép)
    const redline = audit.redline_diff || {};
    const redlineCopySrc = document.getElementById('audit-redline-copy-src');
    if (auditRedlineBody) {
      if (redline.original && redline.revised) {
        auditRedlineBody.innerHTML = `<del class="s99">${escapeHtml(redline.original)}</del> <ins class="s100">${escapeHtml(redline.revised)}</ins>`;
        if (redlineCopySrc) redlineCopySrc.textContent = redline.revised;
      } else {
        auditRedlineBody.innerHTML = '<span style="color:#64748B;">Chưa có đề xuất chỉnh sửa câu chữ (Redline) cho tài liệu này.</span>';
        if (redlineCopySrc) redlineCopySrc.textContent = '';
      }
    }

    // Devil's Advocate adversarial findings and suggested guardrail language
    const devilEl = document.getElementById('audit-devils-advocate');
    const devilFindings = audit.devils_advocate || [];
    if (devilEl) {
      devilEl.style.display = devilFindings.length ? 'block' : 'none';
      devilEl.innerHTML = devilFindings.length
        ? `<b>Red-team · Góc nhìn bên đối phương</b>` + devilFindings.map(f => `<p style="margin:7px 0 0"><b>${escapeHtml(f.severity || 'review')} · ${escapeHtml(f.issue || '')}</b><br>${escapeHtml(f.counterparty_argument || '')}<br><small>${escapeHtml(f.clause_ref || '')}</small><br><span>Chốt chặn gợi ý: ${escapeHtml(f.proposed_guardrail || '')}</span></p>`).join('')
        : '';
    }

    // Deterministic internal contradiction findings
    const contradictionsEl = document.getElementById('audit-contradictions');
    const contradictions = audit.internal_contradictions || [];
    if (contradictionsEl) {
      contradictionsEl.style.display = contradictions.length ? 'block' : 'none';
      contradictionsEl.innerHTML = contradictions.length
        ? `<b>Điểm cần đối chiếu nội bộ (${contradictions.length})</b>` + contradictions.map(c => `<p style="margin:7px 0 0"><b>${escapeHtml(c.type || '')}</b> · ${escapeHtml(c.message || '')}<br><small>${escapeHtml((c.references || []).join(', '))} · ${escapeHtml(Array.isArray(c.evidence) ? c.evidence.join(' / ') : (c.evidence || ''))}</small></p>`).join('')
        : '';
    }

    // Ma trận 3 Kịch bản Đàm phán (Scenario Matrix — tránh dùng lại text demo giả)
    const scenarios = audit.negotiation_scenarios || {};
    if (scenarioAggressiveText) {
      scenarioAggressiveText.textContent = scenarios.aggressive?.strategy || 'Chưa có dữ liệu kịch bản cứng rắn cho tài liệu này.';
    }
    if (scenarioBalancedText) {
      scenarioBalancedText.textContent = scenarios.balanced?.strategy || 'Chưa có dữ liệu kịch bản cân bằng cho tài liệu này.';
    }
    if (scenarioConservativeText) {
      scenarioConservativeText.textContent = scenarios.conservative?.strategy || 'Chưa có dữ liệu kịch bản dự phòng cho tài liệu này.';
    }

    // NotebookLM Studio Suite
    const studio = audit.notebooklm_studio || {};
    if (studioBriefingList) {
      const briefingItems = (studio.executive_briefing && studio.executive_briefing.length) ? studio.executive_briefing : [];
      studioBriefingList.innerHTML = briefingItems.length
        ? briefingItems.map(item => `<li>${escapeHtml(item)}</li>`).join('')
        : '<li style="color:#64748B;">Chưa có dữ liệu tóm tắt điều hành cho phiên này.</li>';
    }

    if (studioTimelineList) {
      const milestones = (studio.timeline_milestones && studio.timeline_milestones.length) ? studio.timeline_milestones : [];
      studioTimelineList.innerHTML = milestones.length
        ? milestones.map(m => `
        <div class="timeline-item">
          <div class="timeline-header">
            <span class="timeline-event">${escapeHtml(m.event || '')}</span>
            <span class="timeline-badge">${escapeHtml(m.deadline || '')}</span>
          </div>
        </div>
      `).join('')
        : '<div style="font-size:13px;color:#64748B;padding:8px 0;">Không ghi nhận mốc thời hạn cụ thể trong văn bản.</div>';
    }

    if (studioMissingList) {
      const missing = (studio.missing_clauses && studio.missing_clauses.length) ? studio.missing_clauses : [];
      studioMissingList.innerHTML = missing.length
        ? missing.map(item => `
        <div class="missing-item">
          <span class="missing-icon">⚠️</span>
          <span>${escapeHtml(item)}</span>
        </div>
      `).join('')
        : '<div style="font-size:13px;color:#64748B;padding:8px 0;">Không phát hiện lỗ hổng thiếu điều khoản lớn.</div>';
    }

    if (studioFaqList) {
      const faqs = (studio.suggested_faq && studio.suggested_faq.length) ? studio.suggested_faq : [];
      studioFaqList.innerHTML = faqs.length
        ? faqs.map(f => `
        <div class="faq-item">
          <div class="faq-q">${escapeHtml(f.question || '')}</div>
          <div class="faq-a">${escapeHtml(f.answer || '')}</div>
        </div>
      `).join('')
        : '<div style="font-size:13px;color:#64748B;padding:8px 0;">Chưa có câu hỏi FAQ gợi ý cho tài liệu này.</div>';
    }

    // Extra messages
    const allMsgs = s.messages || [];
    const extraStartIdx = (!hasAuditData && allMsgs.length >= 2 && allMsgs[1]?.role === 'assistant') ? 2 : 1;
    const extraMsgs = allMsgs.slice(extraStartIdx);
    if (auditExtraMessages) {
      if (extraMsgs.length) {
        let lastUserPrompt = (firstUser && firstUser.content) ? firstUser.content : '';
        auditExtraMessages.innerHTML = extraMsgs.map((m, idx) => {
          if (m.role === 'user') {
            lastUserPrompt = m.content || lastUserPrompt;
            if (m.type === 'file' && (m.file_name || (Array.isArray(m.attachments) && m.attachments.length))) {
              const rowAtts = (Array.isArray(m.attachments) && m.attachments.length)
                ? m.attachments
                : [{ file_name: m.file_name, file_size: m.file_size || '' }];
              return `<div class="s69" style="margin-top:10px">${renderUserFileBubbleHtml(rowAtts, '', m.content || '')}</div>`;
            }
            return `<div class="s69" style="margin-top:10px">${escapeHtml(m.content || '')}</div>`;
          } else {
            const msgBodyId = `ai-msg-body-${idx + 1}`;
            return `
              <div class="card s73" style="margin-top:10px" data-msg-idx="${idx + 1}">
                <div class="ai-card-head">
                  <p class="h" style="margin:0">SecureDoc AI</p>
                  <div class="ai-card-actions">
                    ${buildRegenButtonHtml(msgBodyId, lastUserPrompt)}
                    ${buildCopyButtonHtml(msgBodyId, 'Sao chép câu trả lời')}
                  </div>
                </div>
                <div id="${msgBodyId}" class="ai-msg-body md-body">${formatMarkdown(m.content || '')}</div>
              </div>
            `;
          }
        }).join('');
      } else {
        auditExtraMessages.innerHTML = '';
      }
    }
  }

  // ================= 4. LLM-STYLE INSTANT FILE ATTACHMENT & STREAMING AUDIT =================
  const homeAttachmentTray = document.getElementById('home-attachment-tray');
  const auditAttachmentTray = document.getElementById('audit-attachment-tray');
  const homeComposerCard = document.getElementById('home-composer-card');
  const auditComposerCard = document.getElementById('audit-composer-card');
  const DEFAULT_HOME_PLACEHOLDER = homeTextarea ? homeTextarea.placeholder : '';
  const DEFAULT_AUDIT_PLACEHOLDER = auditInput ? auditInput.placeholder : 'Hỏi sâu hơn về Điều 5…';
  const SUPPORTED_EXT_RE = /\.(pdf|docx|txt|csv|md|png|jpe?g|webp)$/i;
  const MEDIA_EXT_RE = /\.(mp4|mov|avi|mkv|webm|flv|wmv|m4v|mp3|wav|ogg|m4a|flac)$/i;
  const AUDIT_INTENT_RE = /(thẩm\s*định|phân\s*tích|rà\s*soát|đánh\s*giá\s*(hợp\s*đồng|rủi\s*ro|điều\s*khoản)|kiểm\s*tra\s*(hợp\s*đồng|rủi\s*ro|điều\s*khoản|pháp\s*lý|luật)|chấm\s*điểm|rủi\s*ro|bất\s*lợi|đối\s*chiếu\s*(luật|pháp\s*lý|quy\s*định)|redline|audit\s*risk|legal\s*check|contract\s*review)/i;

  function isAuditAnalysisPrompt(promptText) {
    return AUDIT_INTENT_RE.test(String(promptText || '').trim());
  }

  const MAX_PENDING_ATTACHMENTS = 10;
  let pendingAttachments = [];
  let attUidSeq = 1;

  function formatClientBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function splitFileNameParts(fileName) {
    const raw = String(fileName || 'tai_lieu');
    const dot = raw.lastIndexOf('.');
    if (dot <= 0 || dot === raw.length - 1) return { stem: raw, ext: '' };
    return { stem: raw.slice(0, dot), ext: raw.slice(dot) };
  }

  function isImageFileName(fileName, mimeType = '') {
    return /^image\//i.test(String(mimeType || '')) || /\.(png|jpe?g|webp)$/i.test(String(fileName || ''));
  }

  function getFileTypeMeta(fileName) {
    const lower = String(fileName || '').toLowerCase();
    if (lower.endsWith('.pdf')) return { label: 'PDF', cls: 'att-icon-badge--pdf' };
    if (lower.endsWith('.docx') || lower.endsWith('.doc')) return { label: 'DOCX', cls: 'att-icon-badge--docx' };
    if (/\.(png|jpe?g|webp)$/.test(lower)) return { label: 'IMG', cls: 'att-icon-badge--img' };
    return { label: 'TXT', cls: 'att-icon-badge--txt' };
  }

  function renderUserFileBubbleHtml(attachmentsOrName, fileSize, promptText) {
    const items = Array.isArray(attachmentsOrName)
      ? attachmentsOrName
      : [{ file_name: attachmentsOrName, file_size: fileSize }];
    const cardsHtml = items.map(item => {
      const fName = item.file_name || item.fileName || 'Tài liệu';
      const fSize = item.file_size || item.fileSize || '';
      const meta = getFileTypeMeta(fName);
      const sizeHtml = fSize ? `<span class="user-file-bubble-size">${escapeHtml(fSize)}</span>` : '';
      return `
        <div class="user-file-bubble-card">
          <span class="user-file-bubble-badge">${escapeHtml(meta.label)}</span>
          <span class="user-file-bubble-info">
            <span class="user-file-bubble-name">${escapeHtml(fName)}</span>
            ${sizeHtml}
          </span>
        </div>
      `;
    }).join('');
    const textHtml = promptText ? `<div style="margin-top:4px">${escapeHtml(promptText)}</div>` : '';
    return `<div class="user-file-bubble-list">${cardsHtml}</div>${textHtml}`;
  }

  function summarizeAttachmentNames(atts) {
    if (!atts || !atts.length) return 'Tài liệu đính kèm';
    if (atts.length === 1) return atts[0].fileName || atts[0].file_name || 'Tài liệu';
    const first = atts[0].fileName || atts[0].file_name || 'Tài liệu';
    return `${first} (+${atts.length - 1} tệp)`;
  }

  function mergeAttachmentPiiCounts(atts) {
    const merged = {};
    (atts || []).forEach(a => {
      if (a && a.pii && typeof a.pii === 'object') {
        Object.entries(a.pii).forEach(([k, v]) => {
          merged[k] = (merged[k] || 0) + (Number(v) || 0);
        });
      }
    });
    return merged;
  }

  // Nén & thu gọn kích thước ảnh ngay trên trình duyệt trước khi upload (giảm 5-15x dung lượng, tăng tốc OCR cực mạnh)
  async function optimizeImageFileBeforeUpload(file, targetName) {
    if (!file || !isImageFileName(targetName || file.name, file.type)) return file;
    if (file.size <= 240 * 1024) return file;
    const MAX_EDGE = 1600;
    try {
      let bitmap = null;
      let width = 0;
      let height = 0;
      if (typeof createImageBitmap === 'function') {
        bitmap = await createImageBitmap(file);
        width = bitmap.width;
        height = bitmap.height;
      } else {
        const url = URL.createObjectURL(file);
        try {
          bitmap = await new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = reject;
            img.src = url;
          });
          width = bitmap.naturalWidth || bitmap.width;
          height = bitmap.naturalHeight || bitmap.height;
        } finally {
          URL.revokeObjectURL(url);
        }
      }
      if (!width || !height) return file;

      const longest = Math.max(width, height);
      const scale = longest > MAX_EDGE ? (MAX_EDGE / longest) : 1;
      const dstW = Math.max(1, Math.round(width * scale));
      const dstH = Math.max(1, Math.round(height * scale));
      const canvas = document.createElement('canvas');
      canvas.width = dstW;
      canvas.height = dstH;
      const ctx = canvas.getContext('2d');
      if (!ctx) return file;
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(0, 0, dstW, dstH);
      ctx.drawImage(bitmap, 0, 0, dstW, dstH);
      if (bitmap && typeof bitmap.close === 'function') bitmap.close();

      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.86));
      if (!blob || (scale === 1 && blob.size >= file.size)) return file;
      const baseStem = splitFileNameParts(targetName || file.name || 'image').stem;
      return new File([blob], `${baseStem}.jpg`, { type: 'image/jpeg', lastModified: Date.now() });
    } catch (e) {
      return file;
    }
  }

  function renderAiWaveLoaderHtml(label = 'Đang phân tích…') {
    return `
      <div class="ai-wave-loader" role="status" aria-live="polite">
        <span class="ai-wave-dots" aria-hidden="true"><span></span><span></span><span></span><span></span></span>
        <span class="ai-wave-label">${escapeHtml(label)}</span>
      </div>
    `;
  }

  function applyPiiCountsToBanner(piiObj) {
    if (!auditPiiCard) return;
    auditPiiCard.style.display = 'flex';
    const counts = piiObj && typeof piiObj === 'object' ? piiObj : {};
    const total = Object.values(counts).reduce((a, b) => a + (Number(b) || 0), 0);
    if (total > 0) {
      if (auditPiiSummary) auditPiiSummary.textContent = `PII Guard đã ẩn ${total} thông tin nhạy cảm`;
    } else {
      if (auditPiiSummary) auditPiiSummary.textContent = piiGuardEnabled ? 'PII Guard đang bật' : 'PII Guard đang tắt';
    }
    if (auditPiiTokens) auditPiiTokens.innerHTML = '';
  }

  function _cleanupAttachmentResources(att, abortActive = true) {
    if (!att) return;
    if (abortActive) {
      if (att._timer) clearInterval(att._timer);
      if (att._xhr) {
        try { att._xhr.abort(); } catch (e) {}
      }
    }
    if (att.previewUrl) {
      try { URL.revokeObjectURL(att.previewUrl); } catch (e) {}
      att.previewUrl = null;
    }
  }

  function removePendingAttachment(attId) {
    const idx = pendingAttachments.findIndex(a => a.id === attId);
    if (idx === -1) return;
    const [removed] = pendingAttachments.splice(idx, 1);
    _cleanupAttachmentResources(removed, true);
    renderAttachmentTrays();
    if (!pendingAttachments.length && homeTextarea) {
      homeTextarea.placeholder = DEFAULT_HOME_PLACEHOLDER;
    }
  }

  function clearPendingAttachment(opts = {}) {
    const abortActive = opts.abortActive !== false;
    pendingAttachments.forEach(att => _cleanupAttachmentResources(att, abortActive));
    pendingAttachments = [];
    renderAttachmentTrays();
    if (homeTextarea) homeTextarea.placeholder = DEFAULT_HOME_PLACEHOLDER;
  }

  function _updateAttachmentPlaceholder() {
    const readyItems = pendingAttachments.filter(a => a.status === 'ready');
    if (!readyItems.length) return;
    const anyContract = readyItems.some(a => a.isContract);
    const activeBox = (window.location.hash === '#audit') ? auditInput : homeTextarea;
    if (activeBox) {
      activeBox.placeholder = anyContract
        ? `Đã nạp ${readyItems.length} tệp · Nhập yêu cầu (VD: Phân tích rủi ro hợp đồng) rồi nhấn Gửi…`
        : `Đã nạp ${readyItems.length} tệp · Nhập câu hỏi hoặc yêu cầu tóm tắt rồi nhấn Gửi…`;
    }
  }

  function renderAttachmentTrays() {
    const trays = [homeAttachmentTray, auditAttachmentTray].filter(Boolean);
    if (!pendingAttachments.length) {
      trays.forEach(t => {
        t.hidden = true;
        t.innerHTML = '';
      });
      return;
    }

    const chipsHtml = pendingAttachments.map(att => {
      const { stem, ext } = splitFileNameParts(att.fileName);
      const meta = getFileTypeMeta(att.fileName);
      const stateCls = att.status === 'ready' ? 'is-ready' : (att.status === 'error' ? 'is-error' : 'is-staging');
      const pct = att.status === 'ready' ? 100 : (att.status === 'error' ? 0 : Math.min(96, Math.max(8, Math.round(att.progress || 12))));
      const elapsedText = typeof att.elapsedSec === 'number' ? `${att.elapsedSec.toFixed(1)}s` : '';

      let subText = `${meta.label}${att.fileSize ? ' · ' + att.fileSize : ''}`;
      let statusPillMarkup = '';

      if (att.status === 'staging') {
        statusPillMarkup = `<span class="att-status-pill"><span class="att-pulse-dot" aria-hidden="true"></span><span>Đang nạp${elapsedText ? ' · ' + elapsedText : ''}</span></span>`;
      } else if (att.status === 'error') {
        subText = att.error || 'Tệp không hợp lệ';
      }

      const fileIconSvg = meta.label === 'IMG'
        ? `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8.5" cy="9.5" r="1.5"/><path d="M21 15l-5-5L5 20"/></svg>`
        : `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/></svg>`;

      const leadingVisual = att.previewUrl
        ? `<img class="att-thumb" src="${att.previewUrl}" alt="${escapeHtml(att.fileName)}" decoding="async">`
        : `<span class="att-icon-badge ${meta.cls}">${fileIconSvg}</span>`;

      const progressRowHtml = att.status === 'staging'
        ? `
          <div class="att-progress-row">
            <progress class="sd-progress is-animating" max="100" value="${pct}" aria-label="Tiến độ nạp tệp đính kèm"></progress>
            <span class="att-progress-pct">${pct}%</span>
          </div>
        `
        : '';

      return `
        <div class="att-chip ${stateCls}" data-att-id="${escapeHtml(att.id)}" role="status" aria-live="polite">
          <div class="att-top-row">
            ${leadingVisual}
            <span class="att-meta">
              <span class="att-filename"><span>${escapeHtml(stem)}</span>${escapeHtml(ext)}</span>
              <span class="att-sub">${escapeHtml(subText)}</span>
            </span>
            <span class="att-actions-right">
              ${statusPillMarkup}
              <button type="button" class="att-remove-btn" data-rm-att="${escapeHtml(att.id)}" aria-label="Gỡ tệp đính kèm ${escapeHtml(att.fileName)}" title="Gỡ tệp">&times;</button>
            </span>
          </div>
          ${progressRowHtml}
        </div>
      `;
    }).join('');

    trays.forEach(t => {
      t.hidden = false;
      t.innerHTML = chipsHtml;
      t.querySelectorAll('.att-remove-btn[data-rm-att]').forEach(rmBtn => {
        rmBtn.addEventListener('click', (e) => {
          e.preventDefault();
          e.stopPropagation();
          removePendingAttachment(rmBtn.dataset.rmAtt);
        });
      });
    });
  }

  function _dedupeAttachmentName(rawName) {
    const clean = rawName || 'tai_lieu';
    const existing = new Set(pendingAttachments.map(a => a.fileName.toLowerCase()));
    if (!existing.has(clean.toLowerCase())) return clean;
    const { stem, ext } = splitFileNameParts(clean);
    let idx = 2;
    while (existing.has(`${stem}-${idx}${ext}`.toLowerCase())) idx++;
    return `${stem}-${idx}${ext}`;
  }

  function stageAttachments(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    let skippedLimit = false;
    for (const file of files) {
      if (pendingAttachments.length >= MAX_PENDING_ATTACHMENTS) {
        skippedLimit = true;
        break;
      }
      stageAttachment(file);
    }
    if (skippedLimit) {
      alert(`Hỗ trợ đính kèm tối đa ${MAX_PENDING_ATTACHMENTS} tệp/ảnh trong một lượt gửi.`);
    }
  }

  function stageAttachment(file) {
    if (!file) return;
    if (pendingAttachments.length >= MAX_PENDING_ATTACHMENTS) {
      alert(`Hỗ trợ đính kèm tối đa ${MAX_PENDING_ATTACHMENTS} tệp/ảnh trong một lượt gửi.`);
      return;
    }

    const rawName = file.name || (isImageFileName('', file.type) ? 'image.png' : 'tai_lieu');
    const fName = _dedupeAttachmentName(rawName);
    const mime = String(file.type || '').toLowerCase();
    const attId = `att_${attUidSeq++}`;

    // Chặn ngay tức thì các tệp Video / Audio / Định dạng không phải văn bản hoặc ảnh chụp hợp đồng
    if (mime.startsWith('video/') || mime.startsWith('audio/') || MEDIA_EXT_RE.test(fName)) {
      pendingAttachments.push({
        id: attId,
        file,
        fileName: fName,
        fileSize: formatClientBytes(file.size),
        previewUrl: null,
        status: 'error',
        progress: 0,
        stagedId: null,
        isContract: false,
        pii: null,
        piiTotal: 0,
        clausesDetected: 0,
        error: 'Không hỗ trợ tệp video/âm thanh — chỉ nhận tài liệu văn bản & ảnh hợp đồng',
        stagePromise: null,
      });
      renderAttachmentTrays();
      return;
    }

    if (!SUPPORTED_EXT_RE.test(fName) && !isImageFileName(fName, mime)) {
      pendingAttachments.push({
        id: attId,
        file,
        fileName: fName,
        fileSize: formatClientBytes(file.size),
        previewUrl: null,
        status: 'error',
        progress: 0,
        stagedId: null,
        isContract: false,
        pii: null,
        piiTotal: 0,
        clausesDetected: 0,
        error: 'Định dạng không hỗ trợ (chỉ nhận .pdf, .docx, .txt, .csv, .md, .png, .jpg, .webp)',
        stagePromise: null,
      });
      renderAttachmentTrays();
      return;
    }

    if (file.size > 15 * 1024 * 1024) {
      alert(`Tệp "${fName}" vượt quá giới hạn tối đa 15 MB.`);
      return;
    }

    const startedAt = performance.now();
    const previewUrl = isImageFileName(fName, mime) ? URL.createObjectURL(file) : null;
    const att = {
      id: attId,
      file,
      fileName: fName,
      fileSize: formatClientBytes(file.size),
      previewUrl,
      status: 'staging',
      progress: 12,
      elapsedSec: 0.1,
      stagedId: null,
      isContract: false,
      docKind: 'general_document',
      pii: null,
      piiTotal: 0,
      clausesDetected: 0,
      error: null,
      stagePromise: null,
      _timer: null,
      _xhr: null,
    };
    pendingAttachments.push(att);
    renderAttachmentTrays();

    const isAuditView = window.location.hash === '#audit';
    if (isAuditView && auditInput) {
      auditInput.placeholder = 'Nhập yêu cầu cho tệp/ảnh đính kèm rồi nhấn Gửi…';
      auditInput.focus();
    } else if (homeTextarea) {
      homeTextarea.placeholder = 'Nhập yêu cầu cho tệp/ảnh đính kèm (có thể chọn thêm nhiều ảnh cùng lúc)…';
      homeTextarea.focus();
    }

    const isStillInTray = () => pendingAttachments.some(a => a.id === attId);

    // Cập nhật % tiến trình mượt mà trong lúc đang nạp (tối ưu tần suất để không gây giật khi nhiều ảnh chạy song song)
    att._timer = setInterval(() => {
      if (att.status !== 'staging') {
        clearInterval(att._timer);
        return;
      }
      att.elapsedSec = (performance.now() - startedAt) / 1000;
      if (att.progress < 92) {
        att.progress = Math.min(92, att.progress + (att.progress < 62 ? 8 : 3));
      }
      if (isStillInTray()) renderAttachmentTrays();
    }, 150);

    att.stagePromise = (async () => {
      // Nén ảnh thông minh ngay trên trình duyệt trước khi gửi lên server
      const uploadFile = await optimizeImageFileBeforeUpload(file, fName);
      if (att.status !== 'staging') return null;

      const fd = new FormData();
      fd.append('file', uploadFile, fName);
      fd.append('pii_guard', piiGuardEnabled ? 'true' : 'false');

      return new Promise((resolve) => {
        const xhr = new XMLHttpRequest();
        att._xhr = xhr;
        xhr.open('POST', '/api/upload/stage', true);
        const authHeaders = getAuthHeaders();
        Object.keys(authHeaders).forEach(k => {
          try { xhr.setRequestHeader(k, authHeaders[k]); } catch (e) {}
        });

        xhr.upload.onprogress = (ev) => {
          if (ev.lengthComputable && ev.total > 0 && att.status === 'staging') {
            const uploadPct = Math.round((ev.loaded / ev.total) * 58);
            if (uploadPct > att.progress) {
              att.progress = uploadPct;
              if (isStillInTray()) renderAttachmentTrays();
            }
          }
        };

        xhr.onload = () => {
          if (att._timer) clearInterval(att._timer);
          att.elapsedSec = (performance.now() - startedAt) / 1000;
          let data = {};
          try { data = JSON.parse(xhr.responseText || '{}'); } catch (e) {}
          if (xhr.status >= 200 && xhr.status < 300 && data.staged_id) {
            att.stagedId = data.staged_id;
            att.fileSize = data.file_size || att.fileSize;
            att.isContract = Boolean(data.is_contract);
            att.ocrPending = Boolean(data.ocr_pending);
            att.docKind = data.doc_kind || (att.isContract ? 'contract' : 'general_document');
            att.pii = data.pii || {};
            att.piiTotal = data.pii_total || 0;
            att.clausesDetected = data.clauses_detected || 0;
            att.progress = 100;
            att.status = 'ready';
            if (isStillInTray()) {
              renderAttachmentTrays();
              _updateAttachmentPlaceholder();
            }
            resolve(data);
          } else {
            att.status = 'error';
            att.progress = 0;
            att.error = data.detail || 'Không đọc được tệp này';
            if (isStillInTray()) renderAttachmentTrays();
            resolve(null);
          }
        };

        xhr.onerror = () => {
          if (att._timer) clearInterval(att._timer);
          att.status = 'error';
          att.progress = 0;
          att.error = 'Lỗi kết nối khi nạp tệp';
          if (isStillInTray()) renderAttachmentTrays();
          resolve(null);
        };

        xhr.send(fd);
      });
    })();
  }

  document.querySelectorAll('.btn-attach-trigger').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      if (globalFileInput) {
        globalFileInput.value = '';
        globalFileInput.click();
      }
    });
  });

  if (globalFileInput) {
    globalFileInput.addEventListener('change', () => {
      if (globalFileInput.files && globalFileInput.files.length) {
        stageAttachments(globalFileInput.files);
        globalFileInput.value = '';
      }
    });
  }

  // Kéo & thả nhiều tệp/ảnh (Drag & Drop) trên cả khung chat Trang chủ lẫn khung chat Audit
  [homeComposerCard, auditComposerCard, homeTextarea].filter(Boolean).forEach(zone => {
    ['dragenter', 'dragover'].forEach(evName => {
      zone.addEventListener(evName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        const card = zone.closest('.card') || zone;
        card.classList.add('is-dragover');
      });
    });
    ['dragleave', 'drop'].forEach(evName => {
      zone.addEventListener(evName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        const card = zone.closest('.card') || zone;
        card.classList.remove('is-dragover');
      });
    });
    zone.addEventListener('drop', (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        stageAttachments(e.dataTransfer.files);
      }
    });
  });

  // Hỗ trợ Ctrl+V dán liên tiếp nhiều ảnh chụp hợp đồng / file từ Clipboard mà không đè lên ảnh cũ
  document.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    const pastedFiles = [];
    for (let i = 0; i < items.length; i++) {
      if (items[i].kind === 'file') {
        const f = items[i].getAsFile();
        if (f) pastedFiles.push(f);
      }
    }
    if (pastedFiles.length) {
      e.preventDefault();
      stageAttachments(pastedFiles);
    }
  });

  function renderLiveAuditProgressHtml(stepIndex, headlineText, pct) {
    const steps = [
      '1. Đọc tệp & OCR',
      '2. PII Token Vault',
      '3. Đối chiếu 591 Luật',
      '4. Chấm điểm & Redline',
    ];
    const pills = steps.map((lbl, idx) => {
      let cls = '';
      let icon = '○';
      if (idx < stepIndex) {
        cls = 'is-done';
        icon = '✓';
      } else if (idx === stepIndex) {
        cls = 'is-active';
        icon = '●';
      }
      return `<span class="audit-step-pill ${cls}">${icon} ${escapeHtml(lbl)}</span>`;
    }).join('');

    return `
      <div class="audit-live-progress" role="status" aria-live="polite">
        <div class="audit-live-head">
          <span style="display:inline-flex;align-items:center;gap:10px;"><span class="ai-wave-dots" aria-hidden="true"><span></span><span></span><span></span><span></span></span><span>${escapeHtml(headlineText)}</span></span>
          <span class="audit-live-pct">${Math.min(100, Math.max(5, Math.round(pct)))}%</span>
        </div>
        <progress class="sd-progress is-animating" max="100" value="${Math.min(100, Math.max(5, Math.round(pct)))}" aria-label="Tiến trình thẩm định hợp đồng"></progress>
        <div class="audit-live-steps">${pills}</div>
      </div>
    `;
  }

  async function runStreamingDocumentAudit(attsInput, customPrompt = '') {
    const atts = Array.isArray(attsInput) ? attsInput : [attsInput].filter(Boolean);
    if (!atts.length) return;
    const displayName = summarizeAttachmentNames(atts);
    const promptDisplay = customPrompt || `Thẩm định rủi ro tài liệu ${displayName}`;
    const role = homePartyRoleSelect?.value || partyRoleSelect?.value || 'neutral';
    const allReady = atts.every(a => a.status === 'ready');

    // Chuyển cảnh TỨC THÌ (0ms) sang không gian hội thoại thay vì treo ở trang chủ
    window.location.hash = 'audit';
    setAuditChatOnlyMode(true);
    if (auditDocName) auditDocName.textContent = displayName;
    if (auditFirstUserMsg) {
      auditFirstUserMsg.style.display = '';
      auditFirstUserMsg.innerHTML = renderUserFileBubbleHtml(atts, '', promptDisplay);
    }
    applyPiiCountsToBanner(mergeAttachmentPiiCounts(atts));
    const riskGridEl = document.querySelector('.view-audit .s74');
    const summaryHeadingEl = auditExecSummary?.parentElement?.querySelector('.h');
    const mainRegenBtn = document.getElementById('audit-main-regen-btn');
    if (riskGridEl) riskGridEl.style.display = 'none';
    if (summaryHeadingEl) summaryHeadingEl.textContent = 'SecureDoc AI · Đang thẩm định';
    if (mainRegenBtn) mainRegenBtn.hidden = true;
    if (auditRecText) auditRecText.textContent = '';
    if (auditCursor) auditCursor.style.display = 'none';
    if (auditExtraMessages) auditExtraMessages.innerHTML = '';

    if (auditExecSummary) {
      auditExecSummary.innerHTML = renderLiveAuditProgressHtml(
        allReady ? 1 : 0,
        allReady
          ? `Đã đọc xong ${displayName} · Đang kích hoạt PII Vault & đối chiếu luật…`
          : `Đang đọc văn bản & OCR ${displayName}…`,
        allReady ? 28 : 14
      );
    }

    const pendingPromises = atts.filter(a => a.status === 'staging' && a.stagePromise).map(a => a.stagePromise);
    if (pendingPromises.length) {
      await Promise.all(pendingPromises);
    }
    const stagedIds = atts.map(a => a.stagedId).filter(Boolean);
    if (!stagedIds.length && (!atts[0] || !atts[0].file)) {
      if (auditExecSummary) {
        auditExecSummary.innerHTML = `<span style="color:#DC2626;font-weight:600;">⚠️ Không thể đọc tệp ${escapeHtml(displayName)}: ${escapeHtml(atts[0]?.error || 'Định dạng không hỗ trợ')}</span>`;
      }
      return;
    }

    const fd = new FormData();
    if (stagedIds.length > 1) {
      fd.append('staged_ids', JSON.stringify(stagedIds));
    } else if (stagedIds.length === 1) {
      fd.append('staged_id', stagedIds[0]);
    } else {
      fd.append('file', atts[0].file);
    }
    fd.append('model', selectedModel);
    fd.append('pii_guard', piiGuardEnabled ? 'true' : 'false');
    fd.append('party_role', role);
    if (customPrompt) fd.append('custom_prompt', customPrompt);

    try {
      const res = await fetch('/api/upload/stream', { method: 'POST', body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        if (res.status === 401) {
          if (String(err.detail || '').includes('GUEST_LIMIT_REACHED')) {
            const modal = document.getElementById('guest-limit-modal');
            if (modal) modal.style.display = 'flex';
            if (auditExecSummary) auditExecSummary.textContent = '🔒 Bạn đã dùng hết 3 lượt trải nghiệm miễn phí. Vui lòng đăng nhập để tiếp tục.';
            return;
          }
          localStorage.removeItem('securedoc_access_token');
        }
        throw new Error(err.detail || 'Lỗi khi thẩm định tài liệu');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let completedSession = null;

      const handleStageEvent = (ev) => {
        if (!ev || !ev.event) return;
        if (ev.event === 'ingest' && auditExecSummary) {
          auditExecSummary.innerHTML = renderLiveAuditProgressHtml(0, `Đang bóc tách nội dung ${ev.file_name || displayName}…`, ev.progress || 18);
        } else if (ev.event === 'pii') {
          applyPiiCountsToBanner(ev.pii);
          if (auditExecSummary) {
            const piiMsg = ev.pii_total > 0 ? `Đã mã hóa ${ev.pii_total} dữ liệu nhạy cảm` : 'Đã kiểm tra an toàn PII';
            auditExecSummary.innerHTML = renderLiveAuditProgressHtml(1, `${piiMsg} · Đang phân tích cấu trúc điều khoản…`, ev.progress || 34);
          }
        } else if (ev.event === 'clauses' && auditExecSummary) {
          const cText = ev.clauses_detected > 0 ? `Phát hiện ${ev.clauses_detected} điều khoản` : 'Đã phân đoạn văn bản';
          auditExecSummary.innerHTML = renderLiveAuditProgressHtml(2, `${cText} · Đang truy xuất kho 591 điều luật Bộ Tư pháp…`, ev.progress || 48);
        } else if (ev.event === 'rag' && auditExecSummary) {
          const lawPreview = Array.isArray(ev.laws) && ev.laws.length ? ` (${ev.laws.slice(0, 2).join(', ')})` : '';
          auditExecSummary.innerHTML = renderLiveAuditProgressHtml(3, `Đã đối chiếu ${ev.laws_count || 5} điều luật${lawPreview} · AI đang chấm điểm rủi ro & Redline…`, ev.progress || 66);
        } else if (ev.event === 'llm' && auditExecSummary) {
          auditExecSummary.innerHTML = renderLiveAuditProgressHtml(3, `Đang tổng hợp điểm rủi ro, Redline & Ma trận 3 kịch bản đàm phán…`, ev.progress || 82);
        } else if (ev.event === 'verified' && auditExecSummary) {
          auditExecSummary.innerHTML = renderLiveAuditProgressHtml(4, `Đã kiểm chứng trích dẫn nguyên văn · Đang mở Live Audit Canvas…`, 96);
        } else if (ev.event === 'cache_hit' && auditExecSummary) {
          auditExecSummary.innerHTML = renderLiveAuditProgressHtml(4, `Khớp bộ nhớ đệm tài liệu · Hoàn tất tức thì!`, 98);
        } else if (ev.event === 'complete' && ev.session) {
          completedSession = ev.session;
        } else if (ev.event === 'error') {
          throw new Error(ev.detail || 'AI không thẩm định được tài liệu');
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nlIdx;
        while ((nlIdx = buffer.indexOf('\n')) !== -1) {
          const line = buffer.slice(0, nlIdx).trim();
          buffer = buffer.slice(nlIdx + 1);
          if (line) {
            handleStageEvent(JSON.parse(line));
          }
        }
      }
      if (buffer.trim()) {
        handleStageEvent(JSON.parse(buffer.trim()));
      }

      if (completedSession) {
        setActiveSessionId(completedSession.id);
        applySessionToViews(completedSession);
        loadSessions();
      }
    } catch (err) {
      if (auditExecSummary) {
        auditExecSummary.innerHTML = `<span style="color:#DC2626;font-weight:600;">⚠️ Không thể thẩm định tài liệu: ${escapeHtml(err.message)}</span>`;
      }
    }
  }

  // Nút nâng cấp 1-click từ phiên Chat đính kèm tệp sang Bảng chấm điểm Live Audit Canvas
  document.addEventListener('click', async (e) => {
    const upBtn = e.target.closest('.btn-upgrade-canvas');
    if (!upBtn) return;
    const sid = upBtn.dataset.upgradeSid || currentSessionId;
    if (!sid) return;
    const origLabel = upBtn.textContent;
    upBtn.disabled = true;
    upBtn.textContent = '⏳ Đang chấm điểm rủi ro & tạo Live Audit Canvas…';
    try {
      const role = partyRoleSelect?.value || homePartyRoleSelect?.value || 'neutral';
      const params = new URLSearchParams({ model: selectedModel, party_role: role });
      const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/audit?${params.toString()}`, { method: 'POST' });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Không thể tạo bảng chấm điểm');
      }
      const updatedSession = await res.json();
      setActiveSessionId(updatedSession.id);
      applySessionToViews(updatedSession);
      loadSessions();
    } catch (err) {
      upBtn.disabled = false;
      upBtn.textContent = origLabel;
      alert(`Không thể chấm điểm rủi ro: ${err.message}`);
    }
  });

  // ================= 5. SEND MESSAGE HANDLERS =================
  // A. Home Send
  if (homeSendBtn && homeTextarea) {
    homeSendBtn.addEventListener('click', (e) => {
      e.preventDefault();
      sendFromHome();
    });
    homeTextarea.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendFromHome();
      }
    });
  }

  let isStreamingChat = false;
  let activeStreamController = null;
  let aiMsgUidSeq = 1;
  const auditScrollContainer = document.querySelector('.view-audit .s68');
  const SEND_ICON_SVG = `<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12l15-8-6 16-2-7z"/></svg>`;
  const STOP_ICON_SVG = `<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor" stroke="none"/></svg>`;

  function stopActiveStream() {
    if (activeStreamController) {
      try { activeStreamController.abort(); } catch (e) {}
      activeStreamController = null;
    }
  }

  function setChatBusyState(busy) {
    isStreamingChat = Boolean(busy);
    if (homeSendBtn) {
      homeSendBtn.disabled = isStreamingChat;
      homeSendBtn.classList.toggle('audit-send-busy', isStreamingChat);
    }
    if (auditSendBtn) {
      auditSendBtn.disabled = false;
      auditSendBtn.classList.toggle('is-stop-mode', isStreamingChat);
      auditSendBtn.innerHTML = isStreamingChat ? STOP_ICON_SVG : SEND_ICON_SVG;
      auditSendBtn.setAttribute('aria-label', isStreamingChat ? 'Dừng tạo phản hồi' : 'Gửi');
      auditSendBtn.title = isStreamingChat ? 'Dừng tạo phản hồi (Esc)' : 'Gửi';
    }
    document.querySelectorAll('.regen-button').forEach(b => { b.disabled = isStreamingChat; });
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isStreamingChat) {
      stopActiveStream();
    }
  });

  function autoScrollAuditPane() {
    if (!auditScrollContainer) return;
    const distFromBottom = auditScrollContainer.scrollHeight - auditScrollContainer.scrollTop - auditScrollContainer.clientHeight;
    if (distFromBottom < 140) {
      auditScrollContainer.scrollTop = auditScrollContainer.scrollHeight;
    }
  }

  function buildRegenButtonHtml(targetId, promptText = '') {
    return `
      <button type="button" class="regen-button" data-regen-target="${escapeHtml(targetId)}" data-prompt="${escapeHtml(promptText)}" aria-label="Tạo lại câu trả lời bằng model đang chọn" title="Tạo lại câu trả lời (dùng model đang chọn)">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12a9 9 0 1 1-2.64-6.36"/><path d="M21 3v6h-6"/></svg>
      </button>
    `;
  }

  document.addEventListener('click', async (e) => {
    const regenBtn = e.target.closest('.regen-button');
    if (!regenBtn || isStreamingChat) return;
    const targetId = regenBtn.dataset.regenTarget;
    const promptText = (regenBtn.dataset.prompt || '').trim();
    const targetEl = targetId ? document.getElementById(targetId) : null;
    if (!targetEl || !promptText) return;

    targetEl.innerHTML = renderAiWaveLoaderHtml(`Đang tạo lại bằng ${auditModelLabel?.textContent || selectedModel}…`);
    autoScrollAuditPane();
    let rawReply = '';
    await streamAiChat(currentSessionId, promptText, (chunk) => {
      rawReply += chunk;
      targetEl.innerHTML = formatMarkdown(rawReply);
      autoScrollAuditPane();
    }, () => {
      targetEl.innerHTML = formatMarkdown(rawReply);
      autoScrollAuditPane();
      loadSessions();
    }, null, { bypassCache: true, regenerate: true });
  });

  function buildCopyButtonHtml(targetId, label = 'Sao chép nội dung') {
    return `
      <span class="copy">
        <button type="button" class="copy-button" command="--copy" commandfor="${escapeHtml(targetId)}" aria-label="${escapeHtml(label)}">
          <svg class="copy-icon-copy" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
          <svg class="copy-icon-check" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 13l4 4L19 7"/></svg>
        </button>
        <span class="copy-tip" role="status"></span>
      </span>
    `;
  }

  // Modern Invoker Commands Copy Button + fallback cho trình duyệt chưa hỗ trợ CommandEvent
  const _copyTimers = new WeakMap();
  let _lastCopyAnnouncement = '';

  function _reportCopyOutcome(button, ok) {
    const tip = button.nextElementSibling;
    clearTimeout(_copyTimers.get(button));
    button.removeAttribute('data-copied');
    button.removeAttribute('data-failed');
    let msg = ok ? 'Đã chép' : 'Lỗi chép';
    if (msg === _lastCopyAnnouncement) msg += '\u00A0';
    _lastCopyAnnouncement = msg;
    if (tip) tip.textContent = '';
    void button.offsetWidth;
    button.setAttribute(ok ? 'data-copied' : 'data-failed', '');
    requestAnimationFrame(() => { if (tip) tip.textContent = msg; });
    _copyTimers.set(button, setTimeout(() => {
      button.removeAttribute('data-copied');
      button.removeAttribute('data-failed');
      if (tip) tip.textContent = '';
    }, 2000));
  }

  async function _handleCopyCommand(button, target) {
    if (!button || !target) return;
    const text = target.matches('input, textarea')
      ? target.value
      : (target.innerText || target.textContent || '').trim();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      _reportCopyOutcome(button, true);
    } catch {
      try {
        const prev = document.activeElement;
        const ta = Object.assign(document.createElement('textarea'), { value: text });
        ta.setAttribute('readonly', '');
        ta.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
        document.body.append(ta);
        ta.select();
        const ok = document.execCommand('copy');
        ta.remove();
        prev?.focus?.({ preventScroll: true });
        _reportCopyOutcome(button, ok);
      } catch {
        _reportCopyOutcome(button, false);
      }
    }
  }

  if ('CommandEvent' in window) {
    document.addEventListener('command', (event) => {
      if (event.command === '--copy') _handleCopyCommand(event.source, event.target);
    }, true);
  } else {
    document.addEventListener('click', (event) => {
      if (event.defaultPrevented) return;
      const button = event.target.closest('button[command="--copy"]');
      if (!button) return;
      const target = document.getElementById(button.getAttribute('commandfor'));
      if (target) _handleCopyCommand(button, target);
    });
  }

  const DEFAULT_FILE_ONLY_PROMPT = 'Hãy tóm tắt ngắn gọn nội dung chính của tệp đính kèm này và hỏi tôi cần hỗ trợ gì tiếp theo.';

  async function sendFromHome() {
    if (isStreamingChat) return;
    const text = (homeTextarea.value || '').trim();
    const allAtts = pendingAttachments.slice();
    if (!text && !allAtts.length) return;

    const validAtts = allAtts.filter(a => a.status !== 'error');
    if (allAtts.length && !validAtts.length) {
      alert(allAtts[0].error || 'Tệp đính kèm không được hỗ trợ.');
      return;
    }

    homeTextarea.value = '';
    if (validAtts.length) {
      // Giữ nguyên các tiến trình stage đang chạy dở thay vì hủy bỏ khi người dùng bấm Gửi sớm
      clearPendingAttachment({ abortActive: false });
      const displayName = summarizeAttachmentNames(validAtts);
      const stillStaging = validAtts.filter(a => a.status === 'staging' && a.stagePromise);
      if (stillStaging.length) {
        window.location.hash = 'audit';
        setAuditChatOnlyMode(true);
        if (auditDocName) auditDocName.textContent = displayName;
        if (auditFirstUserMsg) {
          auditFirstUserMsg.style.display = '';
          auditFirstUserMsg.innerHTML = renderUserFileBubbleHtml(validAtts, '', text);
        }
        if (auditExecSummary) auditExecSummary.innerHTML = renderAiWaveLoaderHtml(`Đang đọc & OCR ${stillStaging.length} tệp đính kèm…`);
        await Promise.all(stillStaging.map(a => a.stagePromise));
      }

      const readyAtts = validAtts.filter(a => a.stagedId);
      const pendingOcrAuditAtts = (text && isAuditAnalysisPrompt(text))
        ? readyAtts.filter(a => a.ocrPending)
        : [];
      if (pendingOcrAuditAtts.length) {
        window.location.hash = 'audit';
        setAuditChatOnlyMode(true);
        if (auditDocName) auditDocName.textContent = displayName;
        if (auditFirstUserMsg) {
          auditFirstUserMsg.style.display = '';
          auditFirstUserMsg.innerHTML = renderUserFileBubbleHtml(validAtts, '', text);
        }
        if (auditExecSummary) auditExecSummary.innerHTML = renderAiWaveLoaderHtml('Đang nhận diện nội dung ảnh & kiểm tra cấu trúc hợp đồng…');
        await Promise.all(pendingOcrAuditAtts.map(async (a) => {
          try {
            const stRes = await fetch(`/api/upload/stage/${encodeURIComponent(a.stagedId)}/status`);
            if (stRes.ok) {
              const st = await stRes.json();
              a.isContract = Boolean(st.is_contract);
              a.pii = st.pii || a.pii;
              a.ocrPending = false;
            }
          } catch (e) {}
        }));
      }
      const hasContractAtt = readyAtts.some(a => a.isContract);

      // CHỈ chuyển sang giao diện phân tích hợp đồng (Live Audit Canvas) khi ĐỒNG THỜI:
      // (1) Có ít nhất 1 tệp/ảnh thuộc Hợp đồng pháp lý
      // (2) Prompt của người dùng có yêu cầu phân tích / thẩm định / rà soát rủi ro
      if (hasContractAtt && text && isAuditAnalysisPrompt(text)) {
        await runStreamingDocumentAudit(readyAtts, text);
        return;
      }

      // Gửi file không kèm prompt, hoặc văn bản thông thường, hoặc câu hỏi thường -> Ở lại chế độ Chat thuần (KHÔNG mở Live Audit Canvas)
      const effectivePrompt = text || DEFAULT_FILE_ONLY_PROMPT;
      window.location.hash = 'audit';
      setAuditChatOnlyMode(true);
      if (auditDocName) auditDocName.textContent = displayName;
      if (auditFirstUserMsg) {
        auditFirstUserMsg.style.display = '';
        auditFirstUserMsg.innerHTML = renderUserFileBubbleHtml(validAtts, '', text);
      }
      applyPiiCountsToBanner(mergeAttachmentPiiCounts(readyAtts));
      const riskGridEl = document.querySelector('.view-audit .s74');
      const summaryHeadingEl = auditExecSummary?.parentElement?.querySelector('.h');
      const mainRegenBtn = document.getElementById('audit-main-regen-btn');
      if (riskGridEl) riskGridEl.style.display = 'none';
      if (summaryHeadingEl) summaryHeadingEl.textContent = 'SecureDoc AI';
      if (mainRegenBtn) { mainRegenBtn.hidden = false; mainRegenBtn.dataset.prompt = effectivePrompt; }
      if (auditRecText) auditRecText.textContent = '';
      if (auditCursor) auditCursor.style.display = 'none';
      if (auditExtraMessages) auditExtraMessages.innerHTML = '';

      if (!readyAtts.length) {
        if (auditExecSummary) {
          auditExecSummary.innerHTML = `<span style="color:#DC2626;font-weight:600;">⚠️ Không thể đọc tệp ${escapeHtml(displayName)}: ${escapeHtml(validAtts[0]?.error || 'Định dạng không hỗ trợ')}</span>`;
        }
        return;
      }
      if (auditExecSummary) auditExecSummary.innerHTML = renderAiWaveLoaderHtml('Đang phân tích tài liệu…');

      const stagedIds = readyAtts.map(a => a.stagedId);
      let rawStreamText = '';
      await streamAiChat(null, effectivePrompt, (chunk) => {
        rawStreamText += chunk;
        if (auditExecSummary) auditExecSummary.innerHTML = formatMarkdown(rawStreamText);
        autoScrollAuditPane();
      }, () => {
        if (auditCursor) auditCursor.style.display = 'none';
        // Chỉ hiển thị nút mở Live Audit Canvas nếu tệp đính kèm thực sự là Hợp đồng pháp lý
        const upBtn = (currentSessionId && hasContractAtt)
          ? `<div><button type="button" class="btn-upgrade-canvas" data-upgrade-sid="${escapeHtml(currentSessionId)}">⚡ Chấm điểm rủi ro toàn diện (Mở Live Audit Canvas)</button></div>`
          : '';
        if (auditExecSummary) auditExecSummary.innerHTML = formatMarkdown(rawStreamText) + upBtn;
        autoScrollAuditPane();
        loadSessions();
      }, stagedIds);
      return;
    }

    window.location.hash = 'audit';
    setAuditChatOnlyMode(true);
    if (auditFirstUserMsg) {
      auditFirstUserMsg.style.display = '';
      auditFirstUserMsg.textContent = text;
    }
    if (auditDocName) auditDocName.textContent = 'Cuộc trò chuyện mới';
    if (auditPiiCard) auditPiiCard.style.display = 'flex';
    if (auditPiiSummary) auditPiiSummary.textContent = 'PII Guard đang bật';
    if (auditPiiTokens) auditPiiTokens.innerHTML = '';
    const riskGridEl = document.querySelector('.view-audit .s74');
    const summaryHeadingEl = auditExecSummary?.parentElement?.querySelector('.h');
    const mainRegenBtn = document.getElementById('audit-main-regen-btn');
    if (riskGridEl) riskGridEl.style.display = 'none';
    if (summaryHeadingEl) summaryHeadingEl.textContent = 'SecureDoc AI';
    if (mainRegenBtn) { mainRegenBtn.hidden = false; mainRegenBtn.dataset.prompt = text; }
    if (auditExecSummary) auditExecSummary.innerHTML = renderAiWaveLoaderHtml('Đang phân tích…');
    if (auditRecText) auditRecText.textContent = '';
    if (auditCursor) auditCursor.style.display = 'none';
    if (auditExtraMessages) auditExtraMessages.innerHTML = '';

    let rawStreamText = '';
    await streamAiChat(null, text, (chunk) => {
      rawStreamText += chunk;
      if (auditExecSummary) auditExecSummary.innerHTML = formatMarkdown(rawStreamText);
      autoScrollAuditPane();
    }, () => {
      if (auditCursor) auditCursor.style.display = 'none';
      if (auditExecSummary) auditExecSummary.innerHTML = formatMarkdown(rawStreamText);
      autoScrollAuditPane();
      loadSessions();
    });
  }

  // B. Audit Send (kiêm nút Stop khi đang stream)
  if (auditSendBtn && auditInput) {
    auditSendBtn.addEventListener('click', (e) => {
      e.preventDefault();
      if (isStreamingChat) {
        stopActiveStream();
        return;
      }
      sendFromAudit();
    });
    auditInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        sendFromAudit();
      }
    });
  }

  async function sendFromAudit() {
    if (isStreamingChat) return;
    const text = (auditInput.value || '').trim();
    const allAtts = pendingAttachments.slice();
    if (!text && !allAtts.length) return;

    const validAtts = allAtts.filter(a => a.status !== 'error');
    if (allAtts.length && !validAtts.length) {
      alert(allAtts[0].error || 'Tệp đính kèm không được hỗ trợ.');
      return;
    }

    auditInput.value = '';
    if (auditInput) auditInput.placeholder = DEFAULT_AUDIT_PLACEHOLDER;

    if (validAtts.length) {
      clearPendingAttachment({ abortActive: false });
      const stillStaging = validAtts.filter(a => a.status === 'staging' && a.stagePromise);
      if (stillStaging.length) {
        await Promise.all(stillStaging.map(a => a.stagePromise));
      }

      const readyAtts = validAtts.filter(a => a.stagedId);
      const pendingOcrAuditAtts = (text && isAuditAnalysisPrompt(text))
        ? readyAtts.filter(a => a.ocrPending)
        : [];
      if (pendingOcrAuditAtts.length) {
        await Promise.all(pendingOcrAuditAtts.map(async (a) => {
          try {
            const stRes = await fetch(`/api/upload/stage/${encodeURIComponent(a.stagedId)}/status`);
            if (stRes.ok) {
              const st = await stRes.json();
              a.isContract = Boolean(st.is_contract);
              a.pii = st.pii || a.pii;
              a.ocrPending = false;
            }
          } catch (e) {}
        }));
      }
      const hasContractAtt = readyAtts.some(a => a.isContract);

      if (hasContractAtt && text && isAuditAnalysisPrompt(text)) {
        await runStreamingDocumentAudit(readyAtts, text);
        return;
      }

      const displayName = summarizeAttachmentNames(validAtts);
      const effectivePrompt = text || DEFAULT_FILE_ONLY_PROMPT;
      if (auditDocName) auditDocName.textContent = displayName;
      if (auditExtraMessages) {
        const userBubble = document.createElement('div');
        userBubble.className = 's69';
        userBubble.style.marginTop = '10px';
        userBubble.innerHTML = renderUserFileBubbleHtml(validAtts, '', text);
        auditExtraMessages.appendChild(userBubble);

        const aiCard = document.createElement('div');
        aiCard.className = 'card s73';
        aiCard.style.marginTop = '10px';
        const streamId = `ai-stream-${++aiMsgUidSeq}`;
        aiCard.innerHTML = `<div class="ai-card-head"><p class="h" style="margin:0">SecureDoc AI</p><div class="ai-card-actions">${buildRegenButtonHtml(streamId, effectivePrompt)}${buildCopyButtonHtml(streamId, 'Sao chép câu trả lời')}</div></div><div id="${streamId}" class="ai-stream-content md-body">${renderAiWaveLoaderHtml('Đang phân tích tài liệu…')}</div>`;
        auditExtraMessages.appendChild(aiCard);
        autoScrollAuditPane();

        const streamEl = aiCard.querySelector('.ai-stream-content');

        applyPiiCountsToBanner(mergeAttachmentPiiCounts(readyAtts));
        if (!readyAtts.length) {
          streamEl.innerHTML = `<span style="color:#DC2626;font-weight:600;">⚠️ Không thể đọc tệp ${escapeHtml(displayName)}: ${escapeHtml(validAtts[0]?.error || 'Định dạng không hỗ trợ')}</span>`;
          return;
        }

        const stagedIds = readyAtts.map(a => a.stagedId);
        let rawReply = '';
        await streamAiChat(currentSessionId, effectivePrompt, (chunk) => {
          rawReply += chunk;
          streamEl.innerHTML = formatMarkdown(rawReply);
          autoScrollAuditPane();
        }, () => {
          const upBtn = (currentSessionId && hasContractAtt)
            ? `<div><button type="button" class="btn-upgrade-canvas" data-upgrade-sid="${escapeHtml(currentSessionId)}">⚡ Chấm điểm rủi ro toàn diện (Mở Live Audit Canvas)</button></div>`
            : '';
          streamEl.innerHTML = formatMarkdown(rawReply) + upBtn;
          autoScrollAuditPane();
          loadSessions();
        }, stagedIds);
      }
      return;
    }

    if (auditExtraMessages) {
      const userBubble = document.createElement('div');
      userBubble.className = 's69';
      userBubble.style.marginTop = '10px';
      userBubble.textContent = text;
      auditExtraMessages.appendChild(userBubble);

      const aiCard = document.createElement('div');
      aiCard.className = 'card s73';
      aiCard.style.marginTop = '10px';
      const streamId = `ai-stream-${++aiMsgUidSeq}`;
      aiCard.innerHTML = `<div class="ai-card-head"><p class="h" style="margin:0">SecureDoc AI</p><div class="ai-card-actions">${buildRegenButtonHtml(streamId, text)}${buildCopyButtonHtml(streamId, 'Sao chép câu trả lời')}</div></div><div id="${streamId}" class="ai-stream-content md-body">${renderAiWaveLoaderHtml('Đang phân tích…')}</div>`;
      auditExtraMessages.appendChild(aiCard);
      autoScrollAuditPane();

      const streamEl = aiCard.querySelector('.ai-stream-content');

      let rawReply = '';
      await streamAiChat(currentSessionId, text, (chunk) => {
        rawReply += chunk;
        streamEl.innerHTML = formatMarkdown(rawReply);
        autoScrollAuditPane();
      }, () => {
        streamEl.innerHTML = formatMarkdown(rawReply);
        autoScrollAuditPane();
        loadSessions();
      });
    }
  }

  // ================= 6. STREAM AI CHAT =================
  async function streamAiChat(sessionId, message, onChunk, onDone, stagedIdsOrId = null, opts = {}) {
    stopActiveStream();
    const controller = new AbortController();
    activeStreamController = controller;
    setChatBusyState(true);
    try {
      const payload = {
        session_id: sessionId,
        message: message,
        model: selectedModel,
        pii_guard: piiGuardEnabled,
        party_role: homePartyRoleSelect?.value || partyRoleSelect?.value || 'neutral',
      };
      if (Array.isArray(stagedIdsOrId)) {
        const cleanIds = stagedIdsOrId.filter(Boolean);
        if (cleanIds.length) {
          payload.staged_ids = cleanIds;
          payload.staged_id = cleanIds[0];
        }
      } else if (stagedIdsOrId) {
        payload.staged_id = stagedIdsOrId;
      }
      if (opts && opts.bypassCache) payload.bypass_cache = true;
      if (opts && opts.regenerate) payload.regenerate = true;
      const guestAgentPrompt = getGuestActiveAgentPrompt();
      if (guestAgentPrompt) payload.agent_instructions = guestAgentPrompt;

      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      const newSid = res.headers.get('X-Session-Id');
      if (newSid) setActiveSessionId(newSid);

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        if (res.status === 401) {
          if (String(err.detail || '').includes('GUEST_LIMIT_REACHED')) {
            const modal = document.getElementById('guest-limit-modal');
            if (modal) modal.style.display = 'flex';
            if (onChunk) onChunk('🔒 Bạn đã dùng hết 3 lượt trải nghiệm miễn phí. Vui lòng đăng nhập để tiếp tục sử dụng không giới hạn.');
          } else {
            localStorage.removeItem('securedoc_access_token');
            if (onChunk) onChunk(`🔒 ${err.detail || 'Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.'}`);
          }
          return;
        }
        throw new Error(err.detail || 'Lỗi từ máy chủ AI');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        const chunk = decoder.decode(value, { stream: true });
        if (chunk) onChunk(chunk);
      }
    } catch (e) {
      if (e && e.name === 'AbortError') {
        onChunk('\n\n*(Đã dừng tạo phản hồi)*');
      } else {
        onChunk(`\n[Lỗi kết nối: ${e.message}]`);
      }
    } finally {
      if (activeStreamController === controller) activeStreamController = null;
      setChatBusyState(false);
      if (onDone) onDone();
    }
  }

  // ================= 7. CHIPS & BUTTONS =================
  // Home Cards
  document.querySelectorAll('.quick-card').forEach(card => {
    card.addEventListener('click', () => {
      const prompt = card.dataset.prompt;
      if (homeTextarea && prompt) {
        homeTextarea.value = prompt;
        homeTextarea.focus();
      }
    });
  });

  // Audit Chips — điền sẵn prompt vào ô chat để người dùng xem/chỉnh thêm rồi mới gửi
  document.querySelectorAll('.quick-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      const prompt = chip.dataset.prompt;
      if (auditInput && prompt) {
        auditInput.value = prompt;
        auditInput.focus();
        auditInput.setSelectionRange(prompt.length, prompt.length);
      }
    });
  });

  // PII Guard Toggle
  if (homePiiBtn) {
    homePiiBtn.addEventListener('click', () => {
      piiGuardEnabled = !piiGuardEnabled;
      if (piiGuardEnabled) {
        homePiiBtn.classList.remove('pii-off');
        if (homePiiLabel) homePiiLabel.textContent = 'PII Guard: On';
        homePiiBtn.style.background = '#D9F2EC';
        homePiiBtn.style.color = '#0B5A4E';
      } else {
        homePiiBtn.classList.add('pii-off');
        if (homePiiLabel) homePiiLabel.textContent = 'PII Guard: Off';
        homePiiBtn.style.background = '#FDE4E1';
        homePiiBtn.style.color = '#9A1B10';
      }
    });
  }

  // Contract version comparison: explicit two-file picker panel (never blocked by Safari/iOS popup policies).
  const compareButton = document.getElementById('btn-compare-versions');
  const originalInput = document.getElementById('compare-original-file');
  const revisedInput = document.getElementById('compare-revised-file');
  const comparePanel = document.getElementById('compare-result-panel');
  if (compareButton && originalInput && revisedInput && comparePanel) {
    let compareFileV1 = null;
    let compareFileV2 = null;

    const renderComparePicker = (resultHtml = '') => {
      comparePanel.style.display = 'block';
      comparePanel.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
          <b>So sánh 2 phiên bản hợp đồng (V1 → V2)</b>
          <button type="button" id="btn-close-compare-panel" style="border:none;background:transparent;cursor:pointer;font-size:15px;color:#64748B;" aria-label="Đóng">✕</button>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;">
          <button type="button" id="btn-pick-v1" class="s89" style="font-size:12px;">1. Chọn bản gốc (V1)${compareFileV1 ? ': ' + escapeHtml(compareFileV1.name) : ''}</button>
          <button type="button" id="btn-pick-v2" class="s89" style="font-size:12px;">2. Chọn bản sửa (V2)${compareFileV2 ? ': ' + escapeHtml(compareFileV2.name) : ''}</button>
          <button type="button" id="btn-run-compare" class="s89" style="font-size:12px;background:#2563EB;color:#fff;border-color:#2563EB;" ${(!compareFileV1 || !compareFileV2) ? 'disabled' : ''}>Bắt đầu so sánh</button>
        </div>
        <div id="compare-output-area">${resultHtml}</div>
      `;
      document.getElementById('btn-close-compare-panel')?.addEventListener('click', () => {
        comparePanel.style.display = 'none';
      });
      document.getElementById('btn-pick-v1')?.addEventListener('click', () => {
        originalInput.value = '';
        originalInput.click();
      });
      document.getElementById('btn-pick-v2')?.addEventListener('click', () => {
        revisedInput.value = '';
        revisedInput.click();
      });
      document.getElementById('btn-run-compare')?.addEventListener('click', async () => {
        if (!compareFileV1 || !compareFileV2) return;
        const runBtn = document.getElementById('btn-run-compare');
        const fd = new FormData();
        fd.append('original_file', compareFileV1);
        fd.append('revised_file', compareFileV2);
        if (runBtn) { runBtn.disabled = true; runBtn.textContent = 'Đang so sánh…'; }
        try {
          const res = await fetch('/api/contracts/compare', { method: 'POST', body: fd });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || 'Không thể so sánh');
          const html = `<p style="margin:6px 0;"><b>${escapeHtml(data.original_name)} → ${escapeHtml(data.revised_name)}</b> · ${data.change_count} thay đổi · ${data.substantive_count} thay đổi trọng yếu · Risk Delta: <b>${escapeHtml(data.risk_direction)} (${data.risk_delta})</b></p><small>${escapeHtml(data.method)}</small>` +
            (data.changes || []).map(c => `<p style="border-top:1px solid #E2E8F0;padding-top:8px"><b>${escapeHtml(c.classification)} · ${escapeHtml(c.topics.join(', ') || 'khác')}</b><br><del>${escapeHtml(c.original)}</del><br><ins>${escapeHtml(c.revised)}</ins></p>`).join('');
          renderComparePicker(html);
        } catch (e) {
          alert(`So sánh thất bại: ${e.message}`);
          renderComparePicker();
        }
      });
    };

    originalInput.addEventListener('change', () => {
      if (originalInput.files?.[0]) {
        compareFileV1 = originalInput.files[0];
        renderComparePicker();
      }
    });
    revisedInput.addEventListener('change', () => {
      if (revisedInput.files?.[0]) {
        compareFileV2 = revisedInput.files[0];
        renderComparePicker();
      }
    });
    compareButton.addEventListener('click', () => {
      renderComparePicker();
      comparePanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  }

  // Native Word tracked-change redline using the selected source DOCX.
  const redlineButton = document.getElementById('btn-word-redline');
  const redlineInput = document.getElementById('redline-source-file');
  if (redlineButton && redlineInput) {
    redlineButton.addEventListener('click', () => {
      if (!currentSessionId) { alert('Hãy mở phiên thẩm định có đề xuất redline trước.'); return; }
      redlineInput.value = ''; redlineInput.click();
    });
    redlineInput.addEventListener('change', async () => {
      const file = redlineInput.files?.[0]; if (!file || !currentSessionId) return;
      const fd = new FormData(); fd.append('file', file);
      try {
        const res = await fetch(`/api/sessions/${currentSessionId}/redline-docx`, { method: 'POST', body: fd });
        if (!res.ok) { const err = await res.json().catch(() => ({})); throw new Error(err.detail || 'Không thể tạo redline'); }
        const blob = await res.blob(); const url = URL.createObjectURL(blob); const a = document.createElement('a');
        a.href = url; a.download = 'SecureDoc_Tracked_Redline.docx'; a.click(); URL.revokeObjectURL(url);
      } catch (e) { alert(`Xuất Word Track Changes thất bại: ${e.message}`); }
    });
  }

  // Export đa định dạng (.docx, .pdf A4, .csv Excel, .md, .json) kèm tùy chọn giải mã PII gốc
  const exportMenu = document.getElementById('export-format-menu');
  if (btnExportDocx && exportMenu) {
    btnExportDocx.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = exportMenu.style.display === 'block';
      closeAllMenus();
      exportMenu.style.display = isOpen ? 'none' : 'block';
    });

    exportMenu.querySelectorAll('.export-fmt-item').forEach(item => {
      item.addEventListener('click', async (e) => {
        e.stopPropagation();
        exportMenu.style.display = 'none';
        if (!currentSessionId) {
          alert('Chưa chọn phiên làm việc để xuất báo cáo.');
          return;
        }
        const fmt = item.dataset.fmt || 'docx';
        const restoreCheckbox = document.getElementById('toggle-restore-pii');
        const restorePii = restoreCheckbox && restoreCheckbox.checked ? 'true' : 'false';
        const params = new URLSearchParams({ fmt, restore_original_pii: restorePii });
        const url = `/api/sessions/${currentSessionId}/export?${params.toString()}`;

        let printWin = null;
        if (fmt === 'pdf') {
          printWin = window.open('', '_blank');
        }

        try {
          const res = await fetch(url);
          if (!res.ok) {
            if (printWin) printWin.close();
            const err = await res.json().catch(() => ({}));
            alert(err.detail || 'Không thể xuất báo cáo cho phiên này.');
            return;
          }

          if (fmt === 'pdf') {
            const htmlText = await res.text();
            if (printWin) {
              printWin.document.open();
              printWin.document.write(htmlText);
              printWin.document.close();
            } else {
              const blob = new Blob([htmlText], { type: 'text/html;charset=utf-8' });
              window.open(URL.createObjectURL(blob), '_blank');
            }
            return;
          }

          const blob = await res.blob();
          const cd = res.headers.get('Content-Disposition') || '';
          let filename = `Bao_Cao_Tham_Dinh.${fmt}`;
          const utf8Match = cd.match(/filename\*=UTF-8''([^;]+)/i);
          if (utf8Match && utf8Match[1]) {
            filename = decodeURIComponent(utf8Match[1]);
          }
          const dlUrl = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = dlUrl;
          a.download = filename;
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(dlUrl), 1500);
        } catch (err) {
          if (printWin) printWin.close();
          alert(`Lỗi khi xuất báo cáo: ${err.message}`);
        }
      });
    });

    document.addEventListener('click', () => {
      exportMenu.style.display = 'none';
    });
  }

  // Clear History
  if (btnClearHistory) {
    btnClearHistory.addEventListener('click', async () => {
      const checkedBoxes = Array.from(document.querySelectorAll('.hist-checkbox:checked'));
      const idsToDelete = checkedBoxes.map(b => b.dataset.id);

      if (idsToDelete.length > 0) {
        if (!confirm(`Xóa ${idsToDelete.length} mục đã chọn trong lịch sử?`)) return;
        await fetch('/api/sessions/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ids: idsToDelete }),
        });
      } else {
        if (!confirm('Xóa toàn bộ lịch sử các phiên thẩm định?')) return;
        await fetch('/api/sessions/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ids: null }),
        });
      }
      await loadSessions();
    });
  }

  // New Conversation buttons & Brand Logo navigation to Home
  const navigateToHome = (e) => {
    if (e) e.preventDefault();
    setActiveSessionId(null);
    clearPendingAttachment();
    if (homeTextarea) homeTextarea.value = '';
    if (typeof window.updateDynamicGreeting === 'function') {
      window.updateDynamicGreeting();
    }
    window.location.hash = 'home';
  };

  const auditBrandLogo = document.getElementById('audit-brand-logo');
  const homeBrandLogo = document.getElementById('home-brand-logo');
  if (auditBrandLogo) auditBrandLogo.addEventListener('click', navigateToHome);
  if (homeBrandLogo) homeBrandLogo.addEventListener('click', navigateToHome);

  if (btnHomeNew) {
    btnHomeNew.addEventListener('click', navigateToHome);
  }
  if (btnAuditNew) {
    btnAuditNew.addEventListener('click', navigateToHome);
  }

  // ================= 7. NOTEBOOKLM STUDIO & SCENARIO MATRIX =================
  // NotebookLM Studio Tab Switching
  document.querySelectorAll('.studio-tab').forEach(tabBtn => {
    tabBtn.addEventListener('click', () => {
      const tab = tabBtn.dataset.tab;
      document.querySelectorAll('.studio-tab').forEach(b => b.classList.toggle('active', b === tabBtn));
      document.querySelectorAll('.studio-view').forEach(view => {
        if (view.id === `studio-view-${tab}`) {
          view.style.display = 'block';
          view.classList.add('active');
        } else {
          view.style.display = 'none';
          view.classList.remove('active');
        }
      });
    });
  });

  // Scenario Matrix Apply Buttons
  document.querySelectorAll('.scenario-apply-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const sc = btn.dataset.scenario;
      let promptText = '';
      if (sc === 'aggressive') {
        const text = document.getElementById('scenario-aggressive-text')?.textContent || '';
        promptText = `Hãy giúp tôi soạn thảo lại các điều khoản trong hợp đồng này theo KỊCH BẢN CỨNG RẮN (Thế Áp Đảo): ${text}`;
      } else if (sc === 'balanced') {
        const text = document.getElementById('scenario-balanced-text')?.textContent || '';
        promptText = `Hãy giúp tôi soạn thảo lại các điều khoản trong hợp đồng này theo KỊCH BẢN CÂN BẰNG (Win - Win): ${text}`;
      } else if (sc === 'conservative') {
        const text = document.getElementById('scenario-conservative-text')?.textContent || '';
        promptText = `Hãy giúp tôi soạn thảo lại các điều khoản trong hợp đồng này theo KỊCH BẢN DỰ PHÒNG (Phòng Thủ): ${text}`;
      }
      if (auditInput && promptText) {
        auditInput.value = promptText;
        sendFromAudit();
      }
    });
  });

  // ================= 8. TWO-MODE DYNAMIC SIDEBARS =================
  const auditSidebar = document.getElementById('audit-sidebar');
  const homeSidebar = document.getElementById('home-sidebar');

  // Audit Sidebar: Expand to Full Wide / Collapse to Narrow
  const btnCollapseAuditSide = document.getElementById('btn-collapse-audit-side');
  const btnAuditFullNew = document.getElementById('btn-audit-full-new');

  if (btnToggleAuditSide) {
    btnToggleAuditSide.addEventListener('click', () => {
      if (auditSidebar) {
        auditSidebar.classList.remove('is-narrow');
        auditSidebar.classList.add('is-wide');
        localStorage.setItem('audit_sidebar_state', 'wide');
      }
    });
  }

  const btnAuditHistory = document.getElementById('btn-audit-history');
  const btnAuditPinned = document.getElementById('btn-audit-pinned');
  [btnAuditHistory, btnAuditPinned].filter(Boolean).forEach(btn => {
    btn.addEventListener('click', () => {
      if (auditSidebar) {
        auditSidebar.classList.remove('is-narrow');
        auditSidebar.classList.add('is-wide');
        localStorage.setItem('audit_sidebar_state', 'wide');
      }
      if (btn === btnAuditHistory) {
        const listEl = document.getElementById('audit-history-list');
        if (listEl) listEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  });

  if (btnCollapseAuditSide) {
    btnCollapseAuditSide.addEventListener('click', () => {
      if (auditSidebar) {
        auditSidebar.classList.remove('is-wide');
        auditSidebar.classList.add('is-narrow');
        localStorage.setItem('audit_sidebar_state', 'narrow');
      }
    });
  }

  if (btnAuditFullNew) {
    btnAuditFullNew.addEventListener('click', () => {
      if (homeTextarea) homeTextarea.value = '';
      window.location.hash = 'home';
    });
  }

  // Home Sidebar: Collapse to Narrow / Expand to Full Wide
  const btnExpandHomeSide = document.getElementById('btn-expand-home-side');
  const btnHomeNarrowNew = document.getElementById('btn-home-narrow-new');

  if (btnCloseHomeSide) {
    btnCloseHomeSide.addEventListener('click', () => {
      if (homeSidebar) {
        homeSidebar.classList.remove('is-wide');
        homeSidebar.classList.add('is-narrow');
        localStorage.setItem('home_sidebar_state', 'narrow');
      }
    });
  }

  if (btnExpandHomeSide) {
    btnExpandHomeSide.addEventListener('click', () => {
      if (homeSidebar) {
        homeSidebar.classList.remove('is-narrow');
        homeSidebar.classList.add('is-wide');
        localStorage.setItem('home_sidebar_state', 'wide');
      }
    });
  }

  if (btnHomeNarrowNew) {
    btnHomeNarrowNew.addEventListener('click', () => {
      if (homeTextarea) homeTextarea.value = '';
      window.location.hash = 'home';
    });
  }

  // Restore saved sidebar states (if any)
  if (localStorage.getItem('audit_sidebar_state') === 'wide') {
    if (auditSidebar) {
      auditSidebar.classList.remove('is-narrow');
      auditSidebar.classList.add('is-wide');
    }
  }
  if (localStorage.getItem('home_sidebar_state') === 'narrow') {
    if (homeSidebar) {
      homeSidebar.classList.remove('is-wide');
      homeSidebar.classList.add('is-narrow');
    }
  }

  const auditResizer = document.getElementById('audit-resizer');

  // Draggable Splitter between Chat and Live Audit Canvas
  const chatPane = document.querySelector('.view-audit .s64');
  const splitContainer = document.querySelector('.view-audit .split');

  if (auditResizer && chatPane && splitContainer) {
    let isDragging = false;
    let startX = 0;
    let startWidth = 0;

    // Restore saved width
    const savedWidth = localStorage.getItem('audit_chat_width_pct');
    if (savedWidth) {
      chatPane.style.flex = `0 0 ${savedWidth}`;
    }

    const startDrag = (clientX) => {
      isDragging = true;
      startX = clientX;
      startWidth = chatPane.getBoundingClientRect().width;
      auditResizer.classList.add('is-dragging');
      document.body.classList.add('resizing-col');
    };

    const doDrag = (clientX) => {
      if (!isDragging) return;
      const splitRect = splitContainer.getBoundingClientRect();
      const sidebar = document.querySelector('.view-audit .side');
      let sideWidth = 0;
      if (sidebar && sidebar.offsetParent !== null) {
        sideWidth = sidebar.getBoundingClientRect().width;
      }
      const availableWidth = splitRect.width - sideWidth - 10;
      const deltaX = clientX - startX;
      let newWidth = startWidth + deltaX;

      // Min chat width: 320px, Min canvas width: 360px
      const minW = 320;
      const maxW = availableWidth - 360;
      if (newWidth < minW) newWidth = minW;
      if (newWidth > maxW) newWidth = maxW;

      const pct = ((newWidth / availableWidth) * 100).toFixed(2);
      chatPane.style.flex = `0 0 ${pct}%`;
      localStorage.setItem('audit_chat_width_pct', `${pct}%`);
    };

    const stopDrag = () => {
      if (isDragging) {
        isDragging = false;
        auditResizer.classList.remove('is-dragging');
        document.body.classList.remove('resizing-col');
      }
    };

    auditResizer.addEventListener('mousedown', (e) => {
      startDrag(e.clientX);
      e.preventDefault();
    });

    window.addEventListener('mousemove', (e) => {
      if (isDragging) {
        doDrag(e.clientX);
      }
    });

    window.addEventListener('mouseup', stopDrag);

    auditResizer.addEventListener('touchstart', (e) => {
      if (e.touches && e.touches[0]) {
        startDrag(e.touches[0].clientX);
      }
    }, { passive: true });

    window.addEventListener('touchmove', (e) => {
      if (isDragging && e.touches && e.touches[0]) {
        doDrag(e.touches[0].clientX);
      }
    }, { passive: true });

    window.addEventListener('touchend', stopDrag);

    // Double-click to reset to default 46%
    auditResizer.addEventListener('dblclick', () => {
      chatPane.style.flex = '0 0 46%';
      localStorage.removeItem('audit_chat_width_pct');
    });
  }

  // ================= 8. HELPERS =================
  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function sanitizeSafeHighlightHtml(str) {
    if (!str) return '';
    return escapeHtml(str)
      .replace(/&lt;mark&gt;([\s\S]*?)&lt;\/mark&gt;/gi, '<mark>$1</mark>')
      .replace(/&lt;b&gt;([\s\S]*?)&lt;\/b&gt;/gi, '<b>$1</b>')
      .replace(/\n/g, '<br>');
  }

  const _LATEX_CMD_MAP = {
    rightarrow: '→', to: '→', leftarrow: '←', leftrightarrow: '↔',
    Rightarrow: '⇒', Leftarrow: '⇐', Leftrightarrow: '⇔',
    le: '≤', leq: '≤', ge: '≥', geq: '≥', neq: '≠', ne: '≠',
    approx: '≈', sim: '~', equiv: '≡', times: '×', cdot: '·',
    pm: '±', mp: '∓', div: '÷', infty: '∞', degree: '°',
    alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε',
    lambda: 'λ', mu: 'μ', sigma: 'σ', pi: 'π', theta: 'θ',
    omega: 'ω', Delta: 'Δ', Sigma: 'Σ', Omega: 'Ω',
    ldots: '…', dots: '…',
  };

  function _convertLatexExpr(expr) {
    let s = String(expr || '').trim();
    s = s.replace(/\\(?:text|mathrm|mathbf|textit|operatorname)\{([^{}]*)\}/g, '$1');
    s = s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, '$1/$2');
    s = s.replace(/\\%/g, '%').replace(/\\_/g, '_').replace(/\\,/g, ' ').replace(/\\;/g, ' ');
    s = s.replace(/\\([A-Za-z]+)/g, (m, cmd) => (_LATEX_CMD_MAP[cmd] !== undefined ? _LATEX_CMD_MAP[cmd] : m));
    s = s.replace(/\^\{([^{}]+)\}/g, '<sup>$1</sup>').replace(/\^([0-9A-Za-z+\-])/g, '<sup>$1</sup>');
    s = s.replace(/_\{([^{}]+)\}/g, '<sub>$1</sub>');
    return s;
  }

  function _normalizeInlineLatex(escapedLine) {
    if (!escapedLine || (!escapedLine.includes('$') && !escapedLine.includes('\\'))) return escapedLine;
    // Chuyển đổi $...$ chứa lệnh LaTeX (\...), mũ/chỉ số (^, _), biến toán đơn ($X$, $N$, $n_1$) hoặc % ($8%$)
    // Tuyệt đối không đụng tiền tệ trong văn xuôi như "$100 đến $200"
    let out = escapedLine.replace(/\$([^$\n]{1,120})\$/g, (full, inner) => {
      const trimmedInner = inner.trim();
      const isSingleMathVar = /^[A-Za-z](?:[0-9]|_[A-Za-z0-9]+)?$/.test(trimmedInner);
      const isShortPct = /^[0-9]+(?:[.,][0-9]+)?%$/.test(trimmedInner);
      if (!/[\\^_]/.test(inner) && !isSingleMathVar && !isShortPct) return full;
      return _convertLatexExpr(inner);
    });
    // Hỗ trợ cú pháp inline \( ... \)
    out = out.replace(/\\\(([^)\n]{1,120})\\\)/g, (_, inner) => _convertLatexExpr(inner));
    // Xử lý lệnh LaTeX rời ngoài dấu $ (VD: 800 \rightarrow 960)
    out = out.replace(/\\(rightarrow|leftarrow|leftrightarrow|Rightarrow|Leftarrow|Leftrightarrow|leq|geq|neq|approx|times|pm|div|infty)\b/g, (m, cmd) => _LATEX_CMD_MAP[cmd] || m);
    return out;
  }

  function _renderInlineMd(escapedLine) {
    // Bảo vệ inline code `...` khỏi chuyển đổi LaTeX
    const codeSlots = [];
    const withCodeSlots = escapedLine.replace(/`([^`]+)`/g, (_, code) => {
      const idx = codeSlots.length;
      codeSlots.push(`<code class="md-inline-code">${code}</code>`);
      return `\u0000CODE${idx}\u0000`;
    });
    const formatted = _normalizeInlineLatex(withCodeSlots)
      .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
      .replace(/~~([^~]+)~~/g, '<del>$1</del>')
      .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<i>$2</i>');
    return formatted.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSlots[Number(idx)] || '');
  }

  function _parseTableCells(rowLine) {
    return rowLine.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
  }

  function formatMarkdown(text) {
    if (!text) return '';
    const lines = String(text).replace(/\r\n/g, '\n').split('\n');
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const raw = lines[i];
      const trimmed = raw.trim();

      if (!trimmed) { i++; continue; }

      // Fenced code block
      if (trimmed.startsWith('```')) {
        const codeLines = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith('```')) {
          codeLines.push(lines[i]);
          i++;
        }
        if (i < lines.length) i++;
        out.push(`<pre class="md-pre"><code>${escapeHtml(codeLines.join('\n'))}</code></pre>`);
        continue;
      }

      // Horizontal rule
      if (/^([-*_]){3,}$/.test(trimmed)) {
        out.push('<hr class="md-hr">');
        i++;
        continue;
      }

      // Headings (# .. ######, tự làm sạch lỗi AI lặp ký hiệu như "### ### Tiêu đề")
      const hMatch = trimmed.match(/^(#{1,6})\s+(?:(?:#{1,6})\s+)*(.+?)(?:\s+#+)?$/);
      if (hMatch) {
        const lvl = Math.min(4, Math.max(2, hMatch[1].length + 1));
        out.push(`<h${lvl} class="md-h">${_renderInlineMd(escapeHtml(hMatch[2]))}</h${lvl}>`);
        i++;
        continue;
      }

      // Markdown table (header | separator | body rows)
      if (
        trimmed.includes('|') &&
        i + 1 < lines.length &&
        /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(lines[i + 1])
      ) {
        const headers = _parseTableCells(raw);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim().includes('|') && !lines[i].trim().startsWith('```')) {
          bodyRows.push(_parseTableCells(lines[i]));
          i++;
        }
        const thead = `<thead><tr>${headers.map(h => `<th>${_renderInlineMd(escapeHtml(h))}</th>`).join('')}</tr></thead>`;
        const tbody = `<tbody>${bodyRows.map(r => `<tr>${headers.map((_, ci) => `<td>${_renderInlineMd(escapeHtml(r[ci] || ''))}</td>`).join('')}</tr>`).join('')}</tbody>`;
        out.push(`<div tabindex="0" role="region" aria-label="Bảng phân tích" class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`);
        continue;
      }

      // Blockquote (> ...)
      if (trimmed.startsWith('>')) {
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith('>')) {
          qLines.push(_renderInlineMd(escapeHtml(lines[i].trim().replace(/^>\s?/, ''))));
          i++;
        }
        out.push(`<blockquote class="md-quote">${qLines.join('<br>')}</blockquote>`);
        continue;
      }

      // Unordered list (-, *, •)
      if (/^[-*•]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
          items.push(`<li>${_renderInlineMd(escapeHtml(lines[i].trim().replace(/^[-*•]\s+/, '')))}</li>`);
          i++;
        }
        out.push(`<ul class="md-list">${items.join('')}</ul>`);
        continue;
      }

      // Ordered list (1. 2. ...)
      if (/^\d+[.)]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
          items.push(`<li>${_renderInlineMd(escapeHtml(lines[i].trim().replace(/^\d+[.)]\s+/, '')))}</li>`);
          i++;
        }
        out.push(`<ol class="md-list">${items.join('')}</ol>`);
        continue;
      }

      // Standard paragraph
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,6}\s|```|>|[-*•]\s|\d+[.)]\s|([-*_]){3,}$)/.test(lines[i].trim()) &&
        !(lines[i].trim().includes('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(lines[i + 1]))
      ) {
        pLines.push(_renderInlineMd(escapeHtml(lines[i])));
        i++;
      }
      if (pLines.length) {
        out.push(`<p>${pLines.join('<br>')}</p>`);
      }
    }

    return out.join('');
  }

  // ================= 9. AI SYSTEM & RAG INSPECTOR =================
  function initSystemInspector() {
    const modal = document.getElementById('system-inspector-modal');
    const closeBtn = document.getElementById('btn-close-inspector');
    const openBtns = document.querySelectorAll('.btn-open-inspector');
    if (!modal) return;

    const tabs = modal.querySelectorAll('.inspector-tab');
    const panes = {
      obs: document.getElementById('inspector-pane-obs'),
      rag: document.getElementById('inspector-pane-rag'),
      ingest: document.getElementById('inspector-pane-ingest'),
    };

    const switchTab = (tabName) => {
      tabs.forEach(t => {
        const active = t.dataset.tab === tabName;
        t.classList.toggle('active', active);
        t.style.background = active ? '#0047FF' : '#fff';
        t.style.color = active ? '#fff' : '#334155';
        t.style.borderColor = active ? '#0047FF' : '#E2E8F0';
      });
      Object.entries(panes).forEach(([k, el]) => {
        if (el) el.style.display = k === tabName ? 'block' : 'none';
      });
      if (tabName === 'obs') loadObservability();
      if (tabName === 'rag') loadLawsList();
    };

    const loadObservability = async () => {
      const healthRow = document.getElementById('inspector-health-row');
      const kpiGrid = document.getElementById('inspector-kpi-grid');
      if (healthRow) healthRow.innerHTML = '<div style="grid-column:span 3;color:#64748B;font-size:13px;">Đang tải dữ liệu hệ thống...</div>';
      try {
        const res = await fetch('/api/health');
        const h = await res.json();
        const db = h.database || {};
        const cache = h.semantic_cache || {};
        const tel = h.telemetry || {};
        const integ = h.integrations || {};
        const pgv = integ.pgvector || {};
        const rrk = integ.reranker || {};
        const nv = integ.nvidia_nim || {};
        const rrkLabel = rrk.provider === 'cohere-cloud'
          ? `Reranker: Cohere (${rrk.model || 'rerank-v5.0-pro'})`
          : rrk.provider === 'jina-cloud'
            ? `Reranker: Jina (${rrk.model || 'multilingual'})`
            : rrk.enabled
              ? `Reranker: ${rrk.provider || 'Active'}`
              : 'Reranker: Weighted RRF';

        const cardStyle = 'padding:14px;border-radius:14px;border:1px solid #E2E8F0;background:#F8FAFC;';
        const pillBadge = (ok, label) => `<span style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;background:${ok ? '#ECFDF5' : '#F1F5F9'};color:${ok ? '#047857' : '#64748B'};border:1px solid ${ok ? '#A7F3D0' : '#E2E8F0'};">${ok ? '●' : '○'} ${escapeHtml(label)}</span>`;
        if (healthRow) {
          const pgvActive = pgv.mode === 'supabase-pgvector';
          healthRow.innerHTML = `
            <div style="${cardStyle}">
              <div style="font-size:11px;color:#64748B;font-weight:600;text-transform:uppercase;">Database Engine</div>
              <div style="font-size:15px;font-weight:700;color:${db.status === 'healthy' ? '#059669' : '#DC2626'};margin-top:4px;">● ${escapeHtml(db.status || 'unknown')}</div>
              <div style="font-size:11px;color:#64748B;margin-top:2px;">${escapeHtml(db.engine || 'sqlalchemy')}</div>
            </div>
            <div style="${cardStyle}">
              <div style="font-size:11px;color:#64748B;font-weight:600;text-transform:uppercase;">Local Ollama (On-Prem)</div>
              <div style="font-size:15px;font-weight:700;color:${h.ollama_local === 'available' ? '#059669' : '#D97706'};margin-top:4px;">● ${escapeHtml(h.ollama_local || 'offline')}</div>
              <div style="font-size:11px;color:#64748B;margin-top:2px;">Hybrid LLM Failover</div>
            </div>
            <div style="${cardStyle}">
              <div style="font-size:11px;color:#64748B;font-weight:600;text-transform:uppercase;">Kho Luật Vector RAG</div>
              <div style="font-size:18px;font-weight:700;color:#0047FF;margin-top:4px;">${h.vector_rag_laws_count || 0} điều luật</div>
              <div style="font-size:11px;color:#64748B;margin-top:2px;">${pgvActive ? `Supabase pgvector (${pgv.rows || 0} rows)` : 'In-Memory Hybrid Cosine'}</div>
            </div>
            <div style="grid-column:span 3;display:flex;flex-wrap:wrap;gap:8px;padding-top:2px;">
              ${pillBadge(pgvActive, pgvActive ? `Supabase pgvector (${pgv.rows || 0})` : 'Vector: In-Memory')}
              ${pillBadge(Boolean(rrk.enabled), rrkLabel)}
              ${pillBadge(Boolean(nv.enabled), nv.enabled ? `NVIDIA NIM (${(nv.llm_models || []).length} Open-Weight)` : 'NVIDIA NIM: Off')}
              ${pillBadge(Boolean(nv.safety_guard_enabled), nv.safety_guard_enabled ? 'Guardrail: Nemotron 8B + L1' : 'Guardrail: Regex L1')}
              ${pillBadge(Boolean(nv.gliner_pii_enabled), nv.gliner_pii_enabled ? 'PII Vault v2 + GLiNER2' : 'PII Vault v2 (Local)')}
              ${pillBadge(Boolean(integ.langfuse_enabled), integ.langfuse_enabled ? 'Langfuse Tracing: Active' : 'Langfuse: Off')}
              ${pillBadge(Boolean(integ.sentry_enabled), integ.sentry_enabled ? 'Sentry Monitoring: Active' : 'Sentry: Off')}
              ${pillBadge(true, integ.mistral_ocr_enabled
                ? 'OCR: Mistral + Gemini Vision'
                : (nv.vision_ocr_enabled ? 'OCR: Gemini + Nemotron VL' : 'OCR: Gemini Vision'))}
            </div>
          `;
        }

        if (kpiGrid) {
          kpiGrid.innerHTML = `
            <div style="${cardStyle}">
              <div style="font-size:11px;color:#64748B;font-weight:600;">TỔNG REQUEST AI</div>
              <div style="font-size:20px;font-weight:700;color:#0F2147;margin-top:4px;">${tel.total_requests ?? 0}</div>
              <div style="font-size:11px;color:#64748B;">Độ trễ p95: <b>${tel.latency_p95_ms ?? tel.p95_latency_ms ?? 0} ms</b></div>
            </div>
            <div style="${cardStyle}">
              <div style="font-size:11px;color:#64748B;font-weight:600;">SEMANTIC CACHE HIT</div>
              <div style="font-size:20px;font-weight:700;color:#059669;margin-top:4px;">${cache.hit_rate_pct ?? 0}%</div>
              <div style="font-size:11px;color:#64748B;">${cache.hits ?? 0} hits / ${cache.total_entries ?? 0} mẫu</div>
            </div>
            <div style="${cardStyle}">
              <div style="font-size:11px;color:#64748B;font-weight:600;">CHI PHÍ &amp; TOKEN</div>
              <div style="font-size:20px;font-weight:700;color:#0F2147;margin-top:4px;">$${tel.total_cost_usd ?? tel.estimated_total_cost_usd ?? 0}</div>
              <div style="font-size:11px;color:#059669;">Tiết kiệm Cache: <b>$${cache.saved_cost_usd ?? 0}</b></div>
            </div>
          `;
        }
      } catch (e) {
        if (healthRow) healthRow.innerHTML = '<div style="grid-column:span 3;color:#DC2626;font-size:13px;">Không tải được số liệu hệ thống.</div>';
      }
    };

    const loadLawsList = async () => {
      const listEl = document.getElementById('inspector-laws-list');
      const countEl = document.getElementById('inspector-laws-count');
      if (!listEl) return;
      try {
        const res = await fetch('/api/laws/list');
        const data = await res.json();
        if (countEl) countEl.textContent = data.total || 0;
        listEl.innerHTML = (data.laws || []).map(l => `
          <div style="padding:10px 12px;border-radius:12px;border:1px solid #EEF2F6;background:#FAFCFF;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
              <b style="font-size:12.5px;color:#0F2147;">${escapeHtml(l.law_name)} · ${escapeHtml(l.article)}</b>
              <span style="font-size:11px;padding:2px 8px;border-radius:999px;background:#EFF6FF;color:#0047FF;font-weight:600;">${escapeHtml(l.category || 'law')}</span>
            </div>
            <div style="font-size:12px;color:#334155;font-weight:600;margin-top:3px;">${escapeHtml(l.title)}</div>
            <div style="font-size:11.5px;color:#64748B;margin-top:2px;">${escapeHtml(l.snippet)}</div>
          </div>
        `).join('');
      } catch (e) {
        listEl.innerHTML = '<div style="color:#DC2626;font-size:12px;">Lỗi tải danh sách luật.</div>';
      }
    };

    const runRagSearch = async () => {
      const qInput = document.getElementById('inspector-rag-query');
      const resBox = document.getElementById('inspector-rag-results');
      const q = qInput ? qInput.value.trim() : '';
      if (!q || !resBox) return;
      resBox.innerHTML = '<div style="font-size:12.5px;color:#64748B;">Đang truy xuất Vector RAG...</div>';
      try {
        const res = await fetch(`/api/laws/search?q=${encodeURIComponent(q)}&top_k=4`);
        const data = await res.json();
        if (!data.results || !data.results.length) {
          resBox.innerHTML = '<div style="font-size:12.5px;color:#64748B;">Không tìm thấy điều luật phù hợp.</div>';
          return;
        }
        resBox.innerHTML = data.results.map(r => `
          <div style="padding:11px 13px;border-radius:12px;border:1px solid #BFDBFE;background:#EFF6FF;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <b style="font-size:13px;color:#0047FF;">⚖️ ${escapeHtml(r.law_name)} — ${escapeHtml(r.article)}</b>
              <span style="font-size:11px;font-weight:700;color:#059669;background:#DCFCE7;padding:2px 8px;border-radius:999px;">Điểm RRF: ${Number(r.relevance_score || 0).toFixed(4)}</span>
            </div>
            <div style="font-size:12.5px;font-weight:600;color:#0F2147;margin-top:4px;">${escapeHtml(r.title)}</div>
            <div style="font-size:12px;color:#334155;margin-top:3px;line-height:1.45;">${escapeHtml((r.content || '').slice(0, 260))}...</div>
          </div>
        `).join('');
      } catch (e) {
        resBox.innerHTML = '<div style="color:#DC2626;font-size:12.5px;">Lỗi truy vấn Vector RAG.</div>';
      }
    };

    openBtns.forEach(btn => btn.addEventListener('click', () => {
      modal.style.display = 'flex';
      switchTab('obs');
    }));
    if (closeBtn) closeBtn.addEventListener('click', () => { modal.style.display = 'none'; });
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.style.display = 'none'; });
    tabs.forEach(t => t.addEventListener('click', () => switchTab(t.dataset.tab)));

    const refreshBtn = document.getElementById('btn-inspector-refresh');
    if (refreshBtn) refreshBtn.addEventListener('click', loadObservability);

    const clearCacheBtn = document.getElementById('btn-inspector-clear-cache');
    if (clearCacheBtn) {
      clearCacheBtn.addEventListener('click', async () => {
        await fetch('/api/cache/clear', { method: 'POST' });
        loadObservability();
      });
    }

    const searchBtn = document.getElementById('btn-inspector-rag-search');
    const searchInput = document.getElementById('inspector-rag-query');
    if (searchBtn) searchBtn.addEventListener('click', runRagSearch);
    if (searchInput) searchInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') runRagSearch(); });

    const uploadLawBtn = document.getElementById('btn-inspector-upload-law');
    const statusBox = document.getElementById('inspector-ingest-status');
    if (uploadLawBtn) {
      uploadLawBtn.addEventListener('click', async () => {
        const fileEl = document.getElementById('inspector-law-file');
        if (!fileEl || !fileEl.files.length) {
          if (statusBox) statusBox.textContent = '⚠️ Vui lòng chọn file văn bản luật trước.';
          return;
        }
        const fd = new FormData();
        fd.append('file', fileEl.files[0]);
        if (statusBox) statusBox.textContent = '⏳ Đang nạp và lập chỉ mục Vector...';
        try {
          const res = await fetch('/api/laws/upload', { method: 'POST', body: fd });
          const data = await res.json();
          if (res.ok) {
            if (statusBox) statusBox.textContent = `✅ Đã nạp thành công "${data.file_name}"! Tổng kho RAG: ${data.total_laws_in_db} điều luật.`;
            loadLawsList();
          } else {
            if (statusBox) statusBox.textContent = `❌ Lỗi: ${data.detail || 'Không thể nạp file'}`;
          }
        } catch (e) {
          if (statusBox) statusBox.textContent = '❌ Lỗi kết nối máy chủ.';
        }
      });
    }

    const syncUrlBtn = document.getElementById('btn-inspector-sync-url');
    if (syncUrlBtn) {
      syncUrlBtn.addEventListener('click', async () => {
        const urlEl = document.getElementById('inspector-law-url');
        const url = urlEl ? urlEl.value.trim() : '';
        if (!url) {
          if (statusBox) statusBox.textContent = '⚠️ Vui lòng nhập đường link URL văn bản luật.';
          return;
        }
        if (statusBox) statusBox.textContent = '⏳ Đang cào nội dung luật và đồng bộ Vector DB...';
        try {
          const res = await fetch('/api/laws/sync-url', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url }),
          });
          const data = await res.json();
          if (res.ok) {
            if (statusBox) statusBox.textContent = `✅ Đồng bộ thành công! Đã thêm ${data.newly_added ?? data.new_articles_added ?? 0} điều luật mới.`;
            loadLawsList();
          } else {
            if (statusBox) statusBox.textContent = `❌ Lỗi: ${data.detail || 'Không thể cào link'}`;
          }
        } catch (e) {
          if (statusBox) statusBox.textContent = '❌ Lỗi kết nối máy chủ.';
        }
      });
    }
  }

  // ================= 9B. WORKSPACE SETTINGS (BYOK API KEYS & AGENTS / SKILLS) =================
  const wsSettingsDialog = document.getElementById('workspace-settings-dialog');
  const wsSettingsClose = document.getElementById('ws-settings-close');
  const wsSettingsDone = document.getElementById('ws-settings-done');
  const wsInpKey = document.getElementById('ws-inp-apikey');
  const wsInpModel = document.getElementById('ws-inp-modelid');
  const wsInpBaseUrl = document.getElementById('ws-inp-baseurl');
  const wsBaseUrlWrap = document.getElementById('ws-baseurl-wrap');
  const wsBtnToggleBaseUrl = document.getElementById('ws-btn-toggle-baseurl');
  const wsAutoBadge = document.getElementById('ws-auto-provider-badge');
  const wsSyncCaption = document.getElementById('ws-sync-caption');
  const wsKeyErr = document.getElementById('ws-key-error');
  const wsBtnAddKey = document.getElementById('ws-btn-add-key');
  const wsBtnClearKeys = document.getElementById('ws-btn-clear-keys');
  const wsKeysCount = document.getElementById('ws-keys-count');
  const wsKeysList = document.getElementById('ws-keys-list');
  const wsAgentDropzone = document.getElementById('ws-agent-dropzone');
  const wsInpAgentFile = document.getElementById('ws-inp-agent-file');
  const wsAgentErr = document.getElementById('ws-agent-error');
  const wsAgentsCount = document.getElementById('ws-agents-count');
  const wsAgentsList = document.getElementById('ws-agents-list');
  const wsBtnClearAgents = document.getElementById('ws-btn-clear-agents');

  const WS_PROVIDER_META = {
    openai: { label: 'OpenAI', model: 'gpt-4o' },
    anthropic: { label: 'Anthropic', model: 'claude-sonnet-4-20250514' },
    gemini: { label: 'Gemini', model: 'gemini-2.5-pro' },
    openrouter: { label: 'OpenRouter', model: 'anthropic/claude-sonnet-4' },
    custom: { label: 'Custom', model: 'deepseek-chat' },
  };

  function detectProviderClient(key, baseUrl = '') {
    const k = String(key || '').trim();
    if (String(baseUrl || '').trim()) return 'custom';
    if (!k) return null;
    if (k.startsWith('sk-ant-')) return 'anthropic';
    if (k.startsWith('sk-or-')) return 'openrouter';
    if (k.startsWith('AIza')) return 'gemini';
    if (k.startsWith('sk-')) return 'openai';
    return 'custom';
  }

  function maskKeyClient(k) {
    const s = String(k || '').trim();
    if (s.length <= 10) return '••••••••';
    const pre = (s.startsWith('sk-ant-') || s.startsWith('sk-proj') || s.startsWith('sk-or-')) ? 7 : 5;
    return `${s.slice(0, pre)}••••${s.slice(-4)}`;
  }

  function syncWsAutoDetect() {
    if (!wsInpKey || !wsAutoBadge) return;
    const prov = detectProviderClient(wsInpKey.value, wsInpBaseUrl ? wsInpBaseUrl.value : '');
    if (prov && WS_PROVIDER_META[prov]) {
      wsAutoBadge.textContent = `Auto: ${WS_PROVIDER_META[prov].label}`;
      wsAutoBadge.classList.add('is-detected');
      if (wsInpModel && !wsInpModel.dataset.userEdited) {
        wsInpModel.value = WS_PROVIDER_META[prov].model;
      }
      if (prov === 'custom' && wsBaseUrlWrap) wsBaseUrlWrap.hidden = false;
    } else {
      wsAutoBadge.textContent = 'Auto-detect';
      wsAutoBadge.classList.remove('is-detected');
    }
  }

  function switchWsSettingsTab(tabName) {
    const isKeys = tabName !== 'agents';
    document.querySelectorAll('.ws-settings-tab[data-ws-tab]').forEach(t => {
      const active = t.dataset.wsTab === (isKeys ? 'keys' : 'agents');
      t.classList.toggle('is-active', active);
      t.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    const pKeys = document.getElementById('ws-pane-keys');
    const pAgents = document.getElementById('ws-pane-agents');
    if (pKeys) pKeys.hidden = !isKeys;
    if (pAgents) pAgents.hidden = isKeys;
  }

  function renderWorkspaceKeysList() {
    if (!wsKeysList) return;
    if (wsKeysCount) wsKeysCount.textContent = `Connected Keys (${workspaceKeysCache.length})`;
    if (wsSyncCaption) {
      wsSyncCaption.textContent = isUserAuthenticated
        ? 'Encrypted (AES) & synced to your account.'
        : 'Saved on this browser (sign in to sync across devices).';
    }
    if (!workspaceKeysCache.length) {
      wsKeysList.innerHTML = `<div class="ws-empty-box">No custom keys added — using default system models.</div>`;
      return;
    }
    wsKeysList.innerHTML = workspaceKeysCache.map(item => {
      const provLbl = (WS_PROVIDER_META[item.provider]?.label) || item.provider || 'Custom';
      return `
        <div class="ws-item-row">
          <div class="ws-item-left">
            <span class="model-menu-byok-dot" aria-hidden="true"></span>
            <div class="ws-item-main">
              <div class="ws-item-top">
                <span class="ws-item-name ws-item-name--mono">${escapeHtml(item.model_id)}</span>
                <span class="ws-item-tag">${escapeHtml(provLbl)}</span>
              </div>
              <span class="ws-item-sub">${escapeHtml(item.key_masked || '••••••••')}</span>
            </div>
          </div>
          <button type="button" class="ws-del-btn" data-ws-del-key="${escapeHtml(item.id)}">Delete</button>
        </div>
      `;
    }).join('');

    wsKeysList.querySelectorAll('[data-ws-del-key]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const kid = btn.dataset.wsDelKey;
        if (!kid) return;
        if (isUserAuthenticated) {
          await fetch(`/api/workspace/keys/${encodeURIComponent(kid)}`, { method: 'DELETE' });
        }
        workspaceKeysCache = workspaceKeysCache.filter(x => x.id !== kid);
        if (!isUserAuthenticated) saveGuestKeys(workspaceKeysCache);
        renderWorkspaceKeysList();
        renderAllModelMenus();
      });
    });
  }

  function renderWorkspaceAgentsList() {
    if (!wsAgentsList) return;
    const activeCnt = workspaceAgentsCache.filter(a => a.enabled).length;
    if (wsAgentsCount) wsAgentsCount.textContent = `Imported Agents (${activeCnt} active)`;
    if (!workspaceAgentsCache.length) {
      wsAgentsList.innerHTML = `<div class="ws-empty-box">No Agent or Skill files imported yet.</div>`;
      return;
    }
    wsAgentsList.innerHTML = workspaceAgentsCache.map(a => {
      const sizeText = formatClientBytes(a.size_bytes || 0) || '1 KB';
      return `
        <div class="ws-item-row">
          <div class="ws-item-left">
            <span class="ws-item-ext">${escapeHtml(a.file_ext || 'MD')}</span>
            <div class="ws-item-main">
              <span class="ws-item-name" title="${escapeHtml(a.name)}">${escapeHtml(a.name)}</span>
              <span class="ws-item-sub">${escapeHtml(sizeText)}</span>
            </div>
          </div>
          <div class="ws-item-actions">
            <button type="button" class="ws-toggle ${a.enabled ? 'is-on' : ''}" data-ws-tog-agent="${escapeHtml(a.id)}" role="switch" aria-checked="${a.enabled ? 'true' : 'false'}" aria-label="Toggle ${escapeHtml(a.name)}"></button>
            <button type="button" class="ws-del-btn" data-ws-del-agent="${escapeHtml(a.id)}">Delete</button>
          </div>
        </div>
      `;
    }).join('');

    wsAgentsList.querySelectorAll('[data-ws-tog-agent]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const aid = btn.dataset.wsTogAgent;
        const target = workspaceAgentsCache.find(x => x.id === aid);
        if (!target) return;
        const nextEnabled = !target.enabled;
        target.enabled = nextEnabled;
        renderWorkspaceAgentsList();
        if (isUserAuthenticated) {
          await fetch(`/api/workspace/agents/${encodeURIComponent(aid)}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: nextEnabled }),
          });
        } else {
          saveGuestAgents(workspaceAgentsCache);
        }
      });
    });

    wsAgentsList.querySelectorAll('[data-ws-del-agent]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const aid = btn.dataset.wsDelAgent;
        if (!aid) return;
        if (isUserAuthenticated) {
          await fetch(`/api/workspace/agents/${encodeURIComponent(aid)}`, { method: 'DELETE' });
        }
        workspaceAgentsCache = workspaceAgentsCache.filter(x => x.id !== aid);
        if (!isUserAuthenticated) saveGuestAgents(workspaceAgentsCache);
        renderWorkspaceAgentsList();
      });
    });
  }

  async function loadWorkspaceSettings() {
    if (isUserAuthenticated) {
      try {
        const res = await fetch('/api/workspace/settings');
        if (res.ok) {
          const data = await res.json();
          workspaceKeysCache = Array.isArray(data.keys) ? data.keys : [];
          workspaceAgentsCache = Array.isArray(data.agents) ? data.agents : [];
        }
      } catch (e) {}
    } else {
      workspaceKeysCache = loadGuestKeys();
      workspaceAgentsCache = loadGuestAgents();
    }
    renderWorkspaceKeysList();
    renderWorkspaceAgentsList();
    renderAllModelMenus();
  }

  function openWorkspaceSettingsModal(defaultTab = 'keys') {
    if (!wsSettingsDialog) return;
    document.querySelectorAll('.user-profile-dropdown').forEach(d => { d.style.display = 'none'; });
    document.querySelectorAll('.chevron-icon').forEach(c => { c.style.transform = 'rotate(0deg)'; });
    if (wsKeyErr) { wsKeyErr.hidden = true; wsKeyErr.textContent = ''; }
    if (wsAgentErr) { wsAgentErr.hidden = true; wsAgentErr.textContent = ''; }
    switchWsSettingsTab(defaultTab);
    renderWorkspaceKeysList();
    renderWorkspaceAgentsList();
    if (!wsSettingsDialog.open) wsSettingsDialog.showModal();
    loadWorkspaceSettings();
  }

  async function handleAddWorkspaceKey() {
    if (!wsInpKey) return;
    const rawKey = wsInpKey.value.trim();
    const baseUrl = wsInpBaseUrl ? wsInpBaseUrl.value.trim() : '';
    const prov = detectProviderClient(rawKey, baseUrl) || 'custom';
    const modelId = (wsInpModel ? wsInpModel.value.trim() : '') || (WS_PROVIDER_META[prov]?.model || 'gpt-4o');

    if (wsKeyErr) { wsKeyErr.hidden = true; wsKeyErr.textContent = ''; }
    if (rawKey.length < 8) {
      if (wsKeyErr) { wsKeyErr.hidden = false; wsKeyErr.textContent = 'Please paste a valid API key.'; }
      return;
    }

    if (wsBtnAddKey) wsBtnAddKey.disabled = true;
    try {
      if (isUserAuthenticated) {
        const res = await fetch('/api/workspace/keys', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ api_key: rawKey, model_id: modelId, base_url: baseUrl }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || 'Could not save API key');
        workspaceKeysCache.unshift(data);
      } else {
        workspaceKeysCache.unshift({
          id: `gk_${Date.now().toString(36)}`,
          provider: prov,
          model_id: modelId,
          base_url: baseUrl,
          raw_key: rawKey,
          key_masked: maskKeyClient(rawKey),
        });
        saveGuestKeys(workspaceKeysCache);
      }
      wsInpKey.value = '';
      if (wsInpModel) { wsInpModel.value = ''; wsInpModel.dataset.userEdited = ''; }
      if (wsInpBaseUrl) wsInpBaseUrl.value = '';
      syncWsAutoDetect();
      renderWorkspaceKeysList();
      renderAllModelMenus();
    } catch (err) {
      if (wsKeyErr) { wsKeyErr.hidden = false; wsKeyErr.textContent = err.message || 'Error saving key'; }
    } finally {
      if (wsBtnAddKey) wsBtnAddKey.disabled = false;
    }
  }

  async function handleImportAgentFile(file) {
    if (!file) return;
    if (wsAgentErr) { wsAgentErr.hidden = true; wsAgentErr.textContent = ''; }
    const name = file.name || 'agent.md';
    if (!/\.(md|txt|json|ya?ml)$/i.test(name)) {
      if (wsAgentErr) { wsAgentErr.hidden = false; wsAgentErr.textContent = 'Only .md, .txt, .json, .yaml, .yml files are supported.'; }
      return;
    }
    if (file.size > 2 * 1024 * 1024) {
      if (wsAgentErr) { wsAgentErr.hidden = false; wsAgentErr.textContent = 'File exceeds the 2 MB limit.'; }
      return;
    }

    try {
      if (isUserAuthenticated) {
        const fd = new FormData();
        fd.append('file', file);
        const res = await fetch('/api/workspace/agents', { method: 'POST', body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || 'Could not import file');
        workspaceAgentsCache.unshift(data);
      } else {
        const text = await file.text();
        if (!text.trim()) throw new Error('File is empty.');
        const ext = (name.split('.').pop() || 'MD').toUpperCase();
        workspaceAgentsCache.unshift({
          id: `ga_${Date.now().toString(36)}`,
          name,
          file_ext: ext,
          size_bytes: file.size,
          content: text,
          enabled: true,
        });
        saveGuestAgents(workspaceAgentsCache);
      }
      renderWorkspaceAgentsList();
    } catch (err) {
      if (wsAgentErr) { wsAgentErr.hidden = false; wsAgentErr.textContent = err.message || 'Could not import file'; }
    }
  }

  function initWorkspaceSettings() {
    document.querySelectorAll('.btn-open-workspace-settings').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        openWorkspaceSettingsModal('keys');
      });
    });
    document.querySelectorAll('.ws-settings-tab[data-ws-tab]').forEach(tab => {
      tab.addEventListener('click', () => switchWsSettingsTab(tab.dataset.wsTab));
    });
    if (wsSettingsClose && wsSettingsDialog) wsSettingsClose.addEventListener('click', () => wsSettingsDialog.close());
    if (wsSettingsDone && wsSettingsDialog) wsSettingsDone.addEventListener('click', () => wsSettingsDialog.close());
    if (wsInpKey) wsInpKey.addEventListener('input', syncWsAutoDetect);
    if (wsInpBaseUrl) wsInpBaseUrl.addEventListener('input', syncWsAutoDetect);
    if (wsInpModel) wsInpModel.addEventListener('input', () => { wsInpModel.dataset.userEdited = wsInpModel.value ? '1' : ''; });
    if (wsBtnToggleBaseUrl && wsBaseUrlWrap) {
      wsBtnToggleBaseUrl.addEventListener('click', () => { wsBaseUrlWrap.hidden = !wsBaseUrlWrap.hidden; });
    }
    if (wsBtnAddKey) wsBtnAddKey.addEventListener('click', handleAddWorkspaceKey);
    if (wsBtnClearKeys) {
      wsBtnClearKeys.addEventListener('click', async () => {
        if (!workspaceKeysCache.length) return;
        if (isUserAuthenticated) await fetch('/api/workspace/keys', { method: 'DELETE' });
        workspaceKeysCache = [];
        if (!isUserAuthenticated) saveGuestKeys([]);
        renderWorkspaceKeysList();
        renderAllModelMenus();
      });
    }
    if (wsInpAgentFile) {
      wsInpAgentFile.addEventListener('change', () => {
        if (wsInpAgentFile.files && wsInpAgentFile.files[0]) {
          handleImportAgentFile(wsInpAgentFile.files[0]);
          wsInpAgentFile.value = '';
        }
      });
    }
    if (wsAgentDropzone) {
      ['dragenter', 'dragover'].forEach(ev => wsAgentDropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        wsAgentDropzone.classList.add('is-dragover');
      }));
      ['dragleave', 'drop'].forEach(ev => wsAgentDropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        wsAgentDropzone.classList.remove('is-dragover');
      }));
      wsAgentDropzone.addEventListener('drop', (e) => {
        if (e.dataTransfer?.files?.[0]) handleImportAgentFile(e.dataTransfer.files[0]);
      });
    }
    if (wsBtnClearAgents) {
      wsBtnClearAgents.addEventListener('click', async () => {
        if (!workspaceAgentsCache.length) return;
        if (isUserAuthenticated) await fetch('/api/workspace/agents', { method: 'DELETE' });
        workspaceAgentsCache = [];
        if (!isUserAuthenticated) saveGuestAgents([]);
        renderWorkspaceAgentsList();
      });
    }
    if (wsSettingsDialog && !('closedBy' in HTMLDialogElement.prototype)) {
      const isOut = (e) => {
        const r = wsSettingsDialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let downOut = false;
      wsSettingsDialog.addEventListener('pointerdown', (e) => { downOut = isOut(e); });
      wsSettingsDialog.addEventListener('pointerup', (e) => { if (downOut && isOut(e)) wsSettingsDialog.close(); });
    }
  }

  // ================= STARTUP =================
  initModels();
  initSystemInspector();
  initWorkspaceSettings();

  // Chuyển Tab Chat / Thẩm định trên màn hình điện thoại
  const auditViewEl = document.getElementById('audit');
  document.querySelectorAll('.mob-seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.mob-seg-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      if (auditViewEl) auditViewEl.setAttribute('data-mobile-pane', btn.dataset.pane || 'chat');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });

  // Mobile Slide-out Drawer (☰ Menu -> New Chat + Lịch sử + Tài khoản/Đăng xuất)
  const mobDrawer = document.getElementById('mobile-drawer');
  const mobBackdrop = document.getElementById('mobile-drawer-backdrop');
  const openMobileDrawer = () => {
    renderMobileDrawerHistory();
    if (mobDrawer) mobDrawer.classList.add('open');
    if (mobBackdrop) mobBackdrop.classList.add('open');
  };
  const closeMobileDrawer = () => {
    if (mobDrawer) mobDrawer.classList.remove('open');
    if (mobBackdrop) mobBackdrop.classList.remove('open');
  };
  function renderMobileDrawerHistory() {
    const listEl = document.getElementById('mobile-drawer-history');
    const countEl = document.getElementById('mob-hist-count');
    if (!listEl) return;
    if (countEl) countEl.textContent = sessionsCache.length;
    if (!sessionsCache.length) {
      listEl.innerHTML = '<div style="font-size:12.5px;color:rgba(255,255,255,0.6);padding:8px 4px;">Chưa có lịch sử thẩm định.</div>';
      return;
    }
    listEl.innerHTML = sessionsCache.map(s => `
      <button type="button" class="mob-hist-item" data-sid="${escapeHtml(s.id)}">
        <div style="font-size:13px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(s.title || 'Phiên thẩm định')}</div>
        <div style="font-size:11px;color:rgba(255,255,255,0.68);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(s.subtitle || '')}</div>
      </button>
    `).join('');
    listEl.querySelectorAll('.mob-hist-item').forEach(item => {
      item.addEventListener('click', () => {
        const sid = item.dataset.sid;
        closeMobileDrawer();
        if (sid) openSession(sid);
      });
    });
  }
  document.querySelectorAll('.btn-open-mobile-drawer').forEach(btn => btn.addEventListener('click', openMobileDrawer));
  const closeMobBtn = document.getElementById('btn-close-mobile-drawer');
  if (closeMobBtn) closeMobBtn.addEventListener('click', closeMobileDrawer);
  if (mobBackdrop) mobBackdrop.addEventListener('click', closeMobileDrawer);
  const mobNewChatBtn = document.getElementById('mob-drawer-new-chat');
  if (mobNewChatBtn) {
    mobNewChatBtn.addEventListener('click', () => {
      closeMobileDrawer();
      navigateToHome();
    });
  }
  // Phân quyền RBAC UI: Mặc định ẩn tuyệt đối nút AI System & RAG, chỉ hiện khi Admin được xác thực
  document.querySelectorAll('.btn-open-inspector').forEach(btn => {
    btn.classList.remove('is-admin-visible');
    btn.hidden = true;
    btn.style.display = 'none';
  });
  // Gia hạn JWT tự động (nếu có refresh_token) trước khi nạp hồ sơ & lịch sử phiên
  refreshSupabaseTokenIfNeeded().then(() => {
    fetch('/api/auth/me')
      .then(async r => {
        if (r.status === 401 && localStorage.getItem('securedoc_access_token')) {
          const refreshed = await refreshSupabaseTokenIfNeeded(true);
          if (!refreshed) localStorage.removeItem('securedoc_access_token');
          const retry = await fetch('/api/auth/me');
          return retry.ok ? retry.json() : null;
        }
        return r.ok ? r.json() : null;
      })
      .then(me => {
      if (!me) {
        loadWorkspaceSettings();
        return;
      }
      isUserAuthenticated = Boolean(me.is_authenticated);
      if (me.is_authenticated && me.role === 'admin') {
        document.querySelectorAll('.btn-open-inspector').forEach(btn => {
          btn.classList.add('is-admin-visible');
          btn.hidden = false;
          btn.style.display = '';
        });
      }
      if (!me.is_authenticated && typeof me.guest_remaining_uses === 'number') {
        let hasSavedAccount = false;
        try {
          const raw = localStorage.getItem('securedoc_user');
          const cur = raw ? JSON.parse(raw) : null;
          hasSavedAccount = Boolean(cur && cur.email && cur.email.includes('@'));
        } catch (e) {}
        if (!hasSavedAccount) {
          document.querySelectorAll('.user-profile-slot .s23, .user-profile-slot .menu-user-email').forEach(el => {
            el.textContent = `Còn ${me.guest_remaining_uses}/${me.guest_limit || 3} lượt dùng thử`;
          });
        }
      }
      // Đồng bộ lại tên thật, ảnh đại diện Google & vai trò từ Database
      if (me.is_authenticated && me.name && me.email) {
        try {
          const raw = localStorage.getItem('securedoc_user');
          const cur = raw ? JSON.parse(raw) : {};
          const parts = me.name.trim().split(/\s+/);
          const avatar = parts.length >= 2
            ? (parts[0][0] + parts[parts.length - 1][0]).toUpperCase()
            : me.name.slice(0, 2).toUpperCase();
          const roleLabel = me.role === 'admin' ? 'Quản trị viên (Admin)' : (cur.role || 'Chuyên viên Pháp chế');
          const nextAvatarUrl = me.avatar_url || cur.avatar_url || '';
          if (cur.name !== me.name || cur.email !== me.email || cur.role !== roleLabel || cur.avatar_url !== nextAvatarUrl) {
            const updated = Object.assign({}, cur, {
              name: me.name,
              email: me.email,
              avatar,
              avatar_url: nextAvatarUrl,
              role: roleLabel,
            });
            localStorage.setItem('securedoc_user', JSON.stringify(updated));
          }
          if (typeof window.syncCurrentUserProfile === 'function') {
            window.syncCurrentUserProfile();
          }
        } catch (e) {}
      }
      loadWorkspaceSettings();
    })
    .catch(() => { loadWorkspaceSettings(); });
    loadSessions().then(async () => {
      window.__securedocSessionCount = sessionsCache.length;
      if (typeof window.updateDynamicGreeting === 'function') {
        window.updateDynamicGreeting(undefined, sessionsCache.length);
      }
      if (window.location.hash === '#audit') {
        let savedSid = null;
        try { savedSid = sessionStorage.getItem(ACTIVE_SESSION_STORAGE_KEY); } catch (e) {}
        if (savedSid && sessionsCache.some(s => s.id === savedSid)) {
          const ok = await openSession(savedSid);
          if (ok) return;
        }
        if (sessionsCache.length) {
          await openSession(sessionsCache[0].id);
        } else {
          setActiveSessionId(null);
          window.location.hash = 'home';
        }
      }
    });
  });

  // ================= 10. CHATGPT-STYLE SEARCH PALETTE DIALOG =================
  const chatSearchDialog = document.getElementById('chat-search-dialog');
  const chatSearchInput = document.getElementById('chat-search-input');
  const chatSearchResults = document.getElementById('chat-search-results');
  const chatSearchSectionTitle = document.getElementById('chat-search-section-title');
  const btnCloseChatSearch = document.getElementById('btn-close-chat-search');
  let searchActiveIndex = 0;

  function normalizeSearchText(str) {
    return String(str || '')
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/đ/g, 'd')
      .replace(/Đ/g, 'D')
      .toLowerCase();
  }

  function formatRelativeSessionTime(ts) {
    const num = Number(ts);
    if (!Number.isFinite(num) || num <= 0) return '';
    const diffSec = Math.max(0, Math.floor(Date.now() / 1000 - num));
    if (diffSec < 60) return 'Vừa xong';
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)} phút trước`;
    if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} giờ trước`;
    const days = Math.floor(diffSec / 86400);
    if (days === 1) return 'Hôm qua';
    if (days < 7) return `${days} ngày trước`;
    return new Date(num * 1000).toLocaleDateString('vi-VN');
  }

  function renderChatSearchResults(query = '') {
    if (!chatSearchResults) return;
    const trimmed = String(query || '').trim();
    const qNorm = normalizeSearchText(trimmed);

    const sorted = [...sessionsCache].sort((a, b) => (Number(b.updated) || 0) - (Number(a.updated) || 0));
    const filtered = qNorm
      ? sorted.filter(s => {
          const hay = normalizeSearchText(`${s.title || ''} ${s.file_name || ''} ${s.subtitle || ''}`);
          return hay.includes(qNorm);
        })
      : sorted.slice(0, 12);

    if (chatSearchSectionTitle) {
      chatSearchSectionTitle.textContent = trimmed
        ? `Matching Results (${filtered.length})`
        : 'Recent Sessions';
    }

    if (!filtered.length) {
      chatSearchResults.innerHTML = `<div class="search-palette-empty">${
        trimmed
          ? 'No matching sessions found.'
          : 'No recent sessions yet.'
      }</div>`;
      searchActiveIndex = -1;
      return;
    }

    searchActiveIndex = 0;
    const chatIcon = `<svg class="search-palette-item-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/></svg>`;
    const docIcon = `<svg class="search-palette-item-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/></svg>`;

    chatSearchResults.innerHTML = filtered.map((s, idx) => {
      const title = s.title || s.file_name || 'Cuộc trò chuyện mới';
      const timeLbl = formatRelativeSessionTime(s.updated);
      const icon = s.file_name ? docIcon : chatIcon;
      return `
        <button type="button" class="search-palette-item${idx === 0 ? ' is-selected' : ''}" data-search-sid="${escapeHtml(s.id)}">
          ${icon}
          <span class="search-palette-item-title">${escapeHtml(title)}</span>
          ${timeLbl ? `<span class="search-palette-item-time">${escapeHtml(timeLbl)}</span>` : ''}
        </button>
      `;
    }).join('');

    chatSearchResults.querySelectorAll('.search-palette-item').forEach((btn, idx) => {
      btn.addEventListener('mouseenter', () => {
        searchActiveIndex = idx;
        updateSearchHighlight();
      });
      btn.addEventListener('click', () => {
        const sid = btn.dataset.searchSid;
        if (chatSearchDialog && chatSearchDialog.open) chatSearchDialog.close();
        if (sid) openSession(sid);
      });
    });
  }

  function updateSearchHighlight() {
    if (!chatSearchResults) return;
    const items = Array.from(chatSearchResults.querySelectorAll('.search-palette-item'));
    items.forEach((el, idx) => {
      el.classList.toggle('is-selected', idx === searchActiveIndex);
      if (idx === searchActiveIndex) {
        el.scrollIntoView({ block: 'nearest' });
      }
    });
  }

  async function openChatSearchDialog() {
    if (!chatSearchDialog) return;
    if (chatSearchInput) chatSearchInput.value = '';
    renderChatSearchResults('');
    if (!chatSearchDialog.open) {
      chatSearchDialog.showModal();
    }
    if (chatSearchInput) {
      chatSearchInput.focus();
    }
    // Đồng bộ mới nhất từ server nếu danh sách hiện tại chưa nạp
    if (!sessionsCache.length) {
      await loadSessions();
      renderChatSearchResults(chatSearchInput ? chatSearchInput.value : '');
    }
  }

  document.querySelectorAll('.btn-open-search').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      openChatSearchDialog();
    });
  });

  if (btnCloseChatSearch && chatSearchDialog) {
    btnCloseChatSearch.addEventListener('click', () => chatSearchDialog.close());
  }

  if (chatSearchInput) {
    chatSearchInput.addEventListener('input', () => {
      renderChatSearchResults(chatSearchInput.value);
    });
    chatSearchInput.addEventListener('keydown', (e) => {
      const items = chatSearchResults ? Array.from(chatSearchResults.querySelectorAll('.search-palette-item')) : [];
      if (!items.length) return;
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        searchActiveIndex = (searchActiveIndex + 1) % items.length;
        updateSearchHighlight();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        searchActiveIndex = (searchActiveIndex - 1 + items.length) % items.length;
        updateSearchHighlight();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        const target = items[searchActiveIndex] || items[0];
        if (target) target.click();
      }
    });
  }

  // Fallback light-dismiss cho Safari (khi chưa hỗ trợ closedby="any")
  if (chatSearchDialog && !('closedBy' in HTMLDialogElement.prototype)) {
    const isOutsideDialog = (e) => {
      const r = chatSearchDialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    chatSearchDialog.addEventListener('pointerdown', (e) => {
      pressedOutside = isOutsideDialog(e);
    });
    chatSearchDialog.addEventListener('pointerup', (e) => {
      if (pressedOutside && isOutsideDialog(e)) chatSearchDialog.close();
    });
  }

  // Phím tắt toàn cục: Ctrl+K / Ctrl+Shift+K mở Tìm kiếm, Ctrl+Shift+O tạo Cuộc trò chuyện mới
  document.addEventListener('keydown', (e) => {
    const key = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && key === 'k') {
      e.preventDefault();
      if (chatSearchDialog && chatSearchDialog.open) {
        chatSearchDialog.close();
      } else {
        openChatSearchDialog();
      }
    } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && key === 'o') {
      e.preventDefault();
      if (chatSearchDialog && chatSearchDialog.open) chatSearchDialog.close();
      navigateToHome();
    }
  });

})();
