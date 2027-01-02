/**
 * CO3101 - Giao diện hỏi đáp tài liệu (Vanilla JavaScript, không cần build).
 * Nội dung từ máy chủ luôn được chèn bằng textContent; riêng câu trả lời Markdown đi qua DOMPurify.
 */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const VIEWS = ['hoi-dap', 'tai-lieu', 'cau-hinh'];
  const EXTENSIONS = ['pdf', 'docx', 'txt'];
  const CHATS_KEY = 'co3101-chats';
  const OPEN_CHAT_KEY = 'co3101-open-chat';
  const MAX_CHATS = 30;

  const state = {
    chats: [],          // { id, time, turns: [{ id, question, partition, data?, error? }] }
    chat: null,         // hội thoại đang mở
    pending: null,      // { turn, controller }
    evidenceTurn: null, // id của lượt đang mở bảng bằng chứng
    partitions: [],
    partition: 'all',   // phân vùng đang xem ở trang Tài liệu
    documents: [],
    stats: null,
    uploading: false,
  };

  // ------------------------------------------------------------- Tiện ích
  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
    return node;
  }

  function icon(name) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('class', 'icon');
    svg.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS(ns, 'use');
    use.setAttribute('href', `#i-${name}`);
    svg.append(use);
    return svg;
  }

  const number = (n) => Number(n).toLocaleString('vi-VN');
  const decimal = (n, digits) =>
    Number(n).toLocaleString('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const fileSize = (kb) => (kb >= 1024 ? `${decimal(kb / 1024, 1)} MB` : `${decimal(kb, kb < 10 ? 1 : 0)} KB`);

  const scoreText = (score) => (score < 0.005 ? '< 0,01' : decimal(score, 2));

  /** Bảng trong PDF được trích thành Markdown: bỏ hàng gạch ngang và ký hiệu định dạng cho dễ đọc. */
  const cleanTable = (text) => (text.includes('|')
    ? text.replace(/^\|?(?:\s*:?-+:?\s*\|)+\s*\n?/gm, '').replace(/<br\s*\/?>/g, ' ').replace(/\*\*|`/g, '').replace(/\|/g, ' | ')
    : text);

  /** Nối các dòng bị PDF ngắt giữa câu; giữ nguyên đoạn mới, gạch đầu dòng và hàng của bảng. */
  const unwrapLines = (text) => cleanTable(text).replace(/([^\n.:;!?|])\n(?=[^\n|•\-–+*#\d[])/g, '$1 ');

  function dateTime(text) {
    const m = /^(\d+)-(\d+)-(\d+) (\d+:\d+)/.exec(text);
    return m ? `${m[3]}/${m[2]}/${m[1]} ${m[4]}` : text;
  }

  /** Chỉ PDF có số trang thật; DOCX và TXT được đọc thành một khối nên luôn là "trang 1". */
  const pageLabel = (ev) => (ev.page && ev.source.toLowerCase().endsWith('.pdf') ? `Trang ${ev.page}` : '');

  function partitionName(id) {
    if (!id || id === 'all') return 'Tất cả tài liệu';
    return id.toLowerCase() === 'default' ? 'Default' : id;
  }

  function toast(message, type = 'success') {
    const node = el('div', { class: `toast ${type}` }, icon(type === 'success' ? 'check' : 'alert'), el('span', {}, message));
    $('toasts').append(node);
    setTimeout(() => node.remove(), type === 'success' ? 4000 : 8000);
  }

  function errorDetail(body, fallback) {
    if (typeof body?.detail === 'string') return body.detail;
    return body?.detail?.[0]?.msg || fallback;
  }

  async function api(path, { json, ...options } = {}) {
    if (json) {
      options.headers = { 'Content-Type': 'application/json' };
      options.body = JSON.stringify(json);
    }
    let res;
    try {
      res = await fetch(path, options);
    } catch (err) {
      if (err.name === 'AbortError') throw err;
      $('offlineBar').hidden = false;
      throw new Error('Không kết nối được máy chủ. Kiểm tra uvicorn còn đang chạy.');
    }
    $('offlineBar').hidden = true;
    const body = await res.json().catch(() => null);
    if (!res.ok) throw new Error(errorDetail(body, `Máy chủ báo lỗi ${res.status}`));
    return body;
  }

  /** Hộp thoại xác nhận hoặc nhập tên. onOk ném lỗi thì hộp thoại vẫn mở và hiện lỗi. */
  function openDialog({ title, text = '', ok, danger = false, input = false, onOk }) {
    const dialog = $('dialog');
    $('dialogTitle').textContent = title;
    $('dialogText').textContent = text;
    $('dialogText').hidden = !text;
    $('dialogField').hidden = !input;
    $('dialogInput').value = '';
    $('dialogError').textContent = '';
    $('dialogOk').textContent = ok;
    $('dialogOk').className = `btn ${danger ? 'btn-danger' : 'btn-primary'}`;
    $('dialogOk').disabled = false;
    $('dialogForm').onsubmit = async (e) => {
      e.preventDefault();
      if ($('dialogOk').disabled) return;
      $('dialogOk').disabled = true;
      try {
        await onOk($('dialogInput').value.trim());
        dialog.close();
      } catch (err) {
        if (input) {
          $('dialogError').textContent = err.message;
          $('dialogInput').focus();
        } else {
          dialog.close();
          toast(err.message, 'error');
        }
      } finally {
        $('dialogOk').disabled = false;
      }
    };
    dialog.showModal();
    (input ? $('dialogInput') : $('dialogCancel')).focus();
  }

  // ------------------------------------------------------------- Điều hướng
  function showView() {
    const hash = location.hash.slice(1);
    const view = VIEWS.includes(hash) ? hash : VIEWS[0];
    for (const v of VIEWS) $(`view-${v}`).hidden = v !== view;
    document.querySelectorAll('.tab').forEach((tab) => {
      if (tab.dataset.view === view) tab.setAttribute('aria-current', 'page');
      else tab.removeAttribute('aria-current');
    });
    if (view === 'hoi-dap') {
      resizeQuestion();
      if (matchMedia('(hover: hover)').matches) $('question').focus();
    }
    refresh();
  }

  async function refresh() {
    try {
      const [parts, docs, stats] = await Promise.all([
        api('/api/partitions'),
        api('/api/documents'),
        api('/api/stats'),
      ]);
      state.partitions = parts.partitions;
      state.documents = docs.documents;
      state.stats = stats;
    } catch (err) {
      if ($('offlineBar').hidden) toast(err.message, 'error');
      renderChatEmpty();
      return;
    }
    if (!state.partitions.some((p) => p.id === state.partition)) state.partition = 'all';
    renderScope();
    renderChatEmpty();
    renderPartitions();
    renderDocuments();
    renderConfig();
  }

  // ------------------------------------------------------------- Hỏi đáp
  function renderScope() {
    const select = $('scopeSelect');
    const current = select.value;
    select.replaceChildren(
      ...state.partitions.map((p) => el('option', { value: p.id }, `${partitionName(p.id)} (${p.file_count})`)),
    );
    select.value = state.partitions.some((p) => p.id === current) ? current : 'all';
  }

  function renderChatEmpty() {
    const box = $('chatEmpty');
    box.hidden = state.chat.turns.length > 0;
    if (!state.stats) {
      box.replaceChildren();
    } else if (state.stats.vector_count === 0) {
      box.replaceChildren(
        el('h1', {}, 'Chưa có tài liệu để tra cứu'),
        el('p', {}, 'Tải lên tệp PDF, DOCX hoặc TXT, rồi quay lại đây đặt câu hỏi.'),
        el('a', { class: 'btn btn-primary', href: '#tai-lieu' }, 'Thêm tài liệu'),
      );
    } else {
      box.replaceChildren(
        el('h1', {}, `Hỏi về ${number(state.stats.raw_files_count)} tài liệu của bạn`),
        el('p', {}, 'Câu trả lời chỉ dựa trên tài liệu đã nạp. Mỗi câu được trả lời riêng, nên hãy hỏi đủ ý trong từng câu.'),
      );
    }
  }

  // ------------------------------------------------------------- Lịch sử trò chuyện (lưu trong trình duyệt)
  const newChat = () => ({ id: `chat-${Date.now()}`, time: Date.now(), turns: [] });

  function saveChats() {
    renderHistory(); // cũng sắp hội thoại mới nhất lên đầu
    const saved = state.chats
      .map((c) => ({ ...c, turns: c.turns.filter((t) => t.data || t.error) }))
      .filter((c) => c.turns.length)
      .slice(0, MAX_CHATS);
    // Hết dung lượng thì bỏ dần hội thoại cũ nhất; bị chặn lưu thì chỉ mất phần lịch sử.
    for (; ; saved.pop()) {
      try {
        localStorage.setItem(CHATS_KEY, JSON.stringify(saved));
        break;
      } catch {
        if (!saved.length) break;
      }
    }
  }

  function readChats() {
    try {
      const saved = JSON.parse(localStorage.getItem(CHATS_KEY));
      return Array.isArray(saved) ? saved.filter((c) => c?.id && Array.isArray(c.turns)) : [];
    } catch {
      return [];
    }
  }

  /** Tải lại trang thì mở tiếp hội thoại cũ; mở tab mới thì bắt đầu hội thoại mới. */
  function loadChats() {
    state.chats = readChats();
    let open = null;
    try { open = sessionStorage.getItem(OPEN_CHAT_KEY); } catch { /* bị chặn */ }
    state.chat = state.chats.find((c) => c.id === open);
    if (!state.chat) {
      state.chat = newChat();
      state.chats.unshift(state.chat);
    }
  }

  function openChat(chat) {
    state.chat = chat;
    try { sessionStorage.setItem(OPEN_CHAT_KEY, chat.id); } catch { /* bị chặn */ }
    closeEvidence();
    closeHistory();
    renderTurns();
    renderChatEmpty();
    renderHistory();
    $('thread').scrollTop = $('thread').scrollHeight;
  }

  function startChat() {
    if (state.chat.turns.length) {
      state.chats = state.chats.filter((c) => c.turns.length);
      state.chats.unshift(newChat());
      openChat(state.chats[0]);
    }
    closeHistory();
    $('question').focus();
  }

  function confirmDeleteChat(chat) {
    openDialog({
      title: 'Xóa hội thoại?',
      text: `“${chat.turns[0].question}” và các câu trả lời trong đó sẽ bị xóa. Tài liệu không bị ảnh hưởng.`,
      ok: 'Xóa hội thoại',
      danger: true,
      onOk: () => {
        if (chat.turns.includes(state.pending?.turn)) state.pending.controller.abort();
        state.chats = state.chats.filter((c) => c !== chat);
        if (chat === state.chat) {
          state.chats.unshift(newChat());
          openChat(state.chats[0]);
        }
        saveChats();
      },
    });
  }

  function renderHistory() {
    state.chats.sort((a, b) => b.time - a.time);
    const day = (time) => new Date(time).setHours(0, 0, 0, 0);
    const today = day(Date.now());
    const yesterday = day(today - 1);
    const groups = new Map();
    for (const chat of state.chats) {
      if (!chat.turns.length) continue;
      const d = day(chat.time);
      const name = d >= today ? 'Hôm nay' : d === yesterday ? 'Hôm qua' : 'Trước đó';
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(chat);
    }
    if (!groups.size) {
      $('historyList').replaceChildren(el('p', { class: 'history-empty' }, 'Các câu hỏi của bạn sẽ hiện ở đây.'));
      return;
    }
    $('historyList').replaceChildren(...[...groups].flatMap(([name, chats]) => [
      el('h3', {}, name),
      el('ul', {}, chats.map((chat) => el('li', { class: 'history-row' },
        el('button', {
          type: 'button', class: 'history-item', title: chat.turns[0].question,
          'aria-current': chat === state.chat && 'true', onclick: () => openChat(chat),
        }, chat.turns[0].question),
        el('button', {
          type: 'button', class: 'icon-btn danger', 'aria-label': `Xóa hội thoại: ${chat.turns[0].question}`,
          title: 'Xóa hội thoại', onclick: () => confirmDeleteChat(chat),
        }, icon('trash'))))),
    ]));
  }

  const closeHistory = () => $('history').classList.remove('open');

  function renderMarkdown(text) {
    const box = el('div', { class: 'answer' });
    if (window.marked && window.DOMPurify) {
      box.innerHTML = DOMPurify.sanitize(marked.parse(text), { FORBID_TAGS: ['img', 'style', 'form', 'input'] });
      box.querySelectorAll('a').forEach((a) => { a.target = '_blank'; a.rel = 'noopener noreferrer'; });
      box.querySelectorAll('table').forEach((t) => {
        const wrap = el('div', { class: 'table-scroll' });
        t.replaceWith(wrap);
        wrap.append(t);
      });
    } else {
      box.append(el('p', { class: 'plain' }, text));
    }
    return box;
  }

  /** Đổi [1] hoặc [1, 3] trong câu trả lời thành nút mở đúng đoạn trích. */
  function linkCitations(box, turn) {
    const count = turn.data.evidences.length;
    const walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      if (!walker.currentNode.parentElement.closest('code, pre, a')) nodes.push(walker.currentNode);
    }
    for (const node of nodes) {
      const parts = node.data.split(/(\[\d+(?:\s*,\s*\d+)*\])/);
      if (parts.length === 1) continue;
      const idsOf = (part) => {
        const ids = part.slice(1, -1).split(',').map((s) => parseInt(s, 10));
        return ids.every((id) => id >= 1 && id <= count) ? ids : null;
      };
      const out = [];
      let group = null; // nhóm số liền trước, để [1][2] nằm chung một cụm
      parts.forEach((part, i) => {
        const ids = i % 2 ? idsOf(part) : null;
        if (!ids) {
          const beforeCite = i % 2 === 0 && i + 1 < parts.length && idsOf(parts[i + 1]);
          if (beforeCite && group && !part.trim()) return;
          group = null;
          if (!beforeCite) {
            out.push(part);
            return;
          }
          // Số đứng sát và không rớt dòng khỏi từ liền trước, như chú thích trong Word.
          const text = part.trimEnd();
          const word = /\S{1,24}$/.exec(text)?.[0] ?? '';
          group = el('span', { class: 'cites' }, word);
          out.push(text.slice(0, text.length - word.length), group);
          return;
        }
        ids.forEach((id) => group.append(el('button', {
          type: 'button',
          class: 'cite',
          'aria-label': `Xem đoạn trích ${id}`,
          title: [turn.data.evidences[id - 1].source, pageLabel(turn.data.evidences[id - 1])].filter(Boolean).join(', '),
          onclick: () => openEvidence(turn, id),
        }, String(id))));
      });
      node.replaceWith(...out);
    }
  }

  function notice(type, title, text) {
    return el('div', { class: `notice ${type}` }, icon('alert'), el('div', {}, el('strong', {}, title), el('p', {}, text)));
  }

  const isModelError = (data) =>
    data.model_used.startsWith('Generation-Error') || data.answer.startsWith('Lỗi kết nối mô hình');

  /** Ẩn nguồn khi mô hình không trích dẫn và mọi đoạn đều gần như không liên quan. */
  const hasSources = (data) => data.evidences.length > 0
    && (isModelError(data) || /\[\d/.test(data.answer) || data.evidences.some((e) => e.score >= 0.01));

  function renderAnswer(turn) {
    const { data } = turn;
    const count = data.evidences.length;
    const parts = [];

    if (data.model_used.startsWith('Extractive-Fallback')) {
      const noKey = data.model_used.includes('No API Key');
      parts.push(notice('warn',
        noKey ? 'Chưa có GEMINI_API_KEY' : 'Mô hình tạm thời không phản hồi',
        noKey
          ? 'Hệ thống chỉ tìm đoạn liên quan, chưa sinh câu trả lời. Thêm khóa vào tệp .env rồi khởi động lại máy chủ.'
          : 'Đang hiển thị đoạn trích có độ phù hợp cao nhất để đối chiếu.'));
      if (data.answer) {
        const box = renderMarkdown(data.answer);
        linkCitations(box, turn);
        parts.push(box);
      }
    } else if (isModelError(data)) {
      // Máy chủ không phân biệt được nguyên nhân khi nhãn lỗi không kèm mã HTTP.
      parts.push(notice('error', 'Không gọi được mô hình ngôn ngữ', data.model_used === 'Generation-Error'
        ? 'Có thể do mất mạng, hết lượt dùng Gemini hoặc sai tên mô hình trong tệp .env. Bạn vẫn xem được các đoạn nguồn bên dưới.'
        : data.answer));
    } else {
      const box = renderMarkdown(data.answer);
      linkCitations(box, turn);
      parts.push(box);
    }

    const actions = el('div', { class: 'turn-actions' });
    if (hasSources(data)) {
      actions.append(el('button', { type: 'button', class: 'btn btn-evidence', onclick: () => toggleEvidence(turn) },
        icon('file'), `Nguồn (${count})`));
    }
    actions.append(el('button', {
      type: 'button', class: 'btn btn-quiet', onclick: () => copyAnswer(turn),
    }, icon('copy'), 'Sao chép'), el('span', { class: 'trace' }, `${decimal(data.latency_seconds, 1)} giây`));
    parts.push(actions);
    return parts;
  }

  function renderTurn(turn) {
    const node = el('article', { class: 'turn', id: turn.id },
      el('div', { class: 'question' },
        el('h2', {}, turn.question),
        el('button', {
          type: 'button', class: 'icon-btn', 'aria-label': 'Xóa câu hỏi này', title: 'Xóa câu hỏi này', onclick: () => deleteTurn(turn),
        }, icon('trash'))));

    if (turn.data) {
      node.append(el('div', { class: 'answer-card' }, renderAnswer(turn)));
    } else if (turn.error) {
      node.append(
        notice('error', 'Chưa trả lời được', turn.error),
        el('div', { class: 'turn-actions' },
          el('button', { type: 'button', class: 'btn', onclick: () => retryTurn(turn) }, icon('retry'), 'Hỏi lại')));
    } else {
      node.append(el('div', { class: 'loading' }, el('span', { class: 'spinner' }), el('span', { class: 'loading-text' }, 'Đang tìm trong tài liệu')));
    }
    return node;
  }

  function updateTurn(turn) {
    const old = $(turn.id);
    if (old) old.replaceWith(renderTurn(turn));
  }

  function renderTurns() {
    $('turns').replaceChildren(...state.chat.turns.map(renderTurn));
    updateChatChrome();
  }

  function updateChatChrome() {
    $('chatEmpty').hidden = state.chat.turns.length > 0;
    const button = $('sendBtn');
    const busy = Boolean(state.pending);
    button.disabled = !busy && !$('question').value.trim();
    button.classList.toggle('stop', busy);
    button.setAttribute('aria-label', busy ? 'Dừng chờ câu trả lời' : 'Gửi câu hỏi');
    button.title = busy ? 'Dừng' : 'Gửi (Enter)';
    button.replaceChildren(icon(busy ? 'stop' : 'send'));
  }

  async function runTurn(turn) {
    const controller = new AbortController();
    state.pending = { turn, controller };
    updateChatChrome();
    const slowHint = setTimeout(() => {
      const text = $(turn.id)?.querySelector('.loading-text');
      if (text) text.textContent = 'Vẫn đang xử lý. Câu hỏi đầu tiên lâu hơn vì máy chủ phải nạp mô hình.';
    }, 8000);

    try {
      turn.data = await api('/api/query', {
        method: 'POST',
        json: { question: turn.question, partition: turn.partition },
        signal: controller.signal,
      });
    } catch (err) {
      turn.error = err.name === 'AbortError' ? 'Bạn đã dừng câu hỏi này.' : err.message;
    } finally {
      clearTimeout(slowHint);
      state.pending = null;
    }

    // Người dùng có thể đã chuyển sang hội thoại khác trong lúc chờ: vẫn lưu, chỉ không vẽ lại.
    if (state.chats.some((c) => c.turns.includes(turn))) saveChats();
    if (state.chat.turns.includes(turn)) {
      updateTurn(turn);
      $(turn.id).scrollIntoView({ block: 'start' });
    }
    updateChatChrome();
  }

  function ask() {
    const question = $('question').value.trim();
    if (!question || state.pending) return;
    const turn = {
      id: `turn-${Date.now()}`,
      question,
      partition: $('scopeSelect').value || 'all',
    };
    state.chat.turns.push(turn);
    state.chat.time = Date.now();
    try { sessionStorage.setItem(OPEN_CHAT_KEY, state.chat.id); } catch { /* bị chặn */ }
    renderHistory();
    $('turns').append(renderTurn(turn));
    $('question').value = '';
    resizeQuestion();
    closeEvidence();
    runTurn(turn);
    $('thread').scrollTop = $('thread').scrollHeight;
  }

  function retryTurn(turn) {
    if (state.pending) return;
    delete turn.error;
    updateTurn(turn);
    runTurn(turn);
  }

  function deleteTurn(turn) {
    if (state.pending?.turn === turn) state.pending.controller.abort();
    state.chat.turns = state.chat.turns.filter((t) => t !== turn);
    if (state.evidenceTurn === turn.id) closeEvidence();
    $(turn.id)?.remove();
    saveChats();
    updateChatChrome();
    renderChatEmpty();
  }

  async function copyAnswer(turn) {
    const sources = (hasSources(turn.data) ? turn.data.evidences : []).map((e) => [`[${e.citation_id}] ${e.source}`, pageLabel(e)].filter(Boolean).join(', '));
    try {
      await navigator.clipboard.writeText([turn.data.answer, sources.join('\n')].filter(Boolean).join('\n\n'));
      toast('Đã sao chép câu trả lời và nguồn');
    } catch {
      toast('Trình duyệt không cho phép sao chép', 'error');
    }
  }

  function openEvidence(turn, citation) {
    state.evidenceTurn = turn.id;
    $('evidenceFor').textContent = turn.question;
    $('evidenceList').replaceChildren(...turn.data.evidences.map(renderEvidence));
    $('evidence').hidden = false;
    document.querySelectorAll('.turn').forEach((t) => t.classList.toggle('selected', t.id === turn.id));

    // Nút "Xem toàn bộ" chỉ xuất hiện khi đoạn trích thực sự bị cắt.
    document.querySelectorAll('.passage').forEach((p) => {
      const text = p.querySelector('.passage-text');
      p.querySelector('.expand').hidden = text.scrollHeight <= text.clientHeight + 2;
    });

    if (citation) {
      const card = $(`passage-${citation}`);
      card.classList.add('marked');
      card.focus({ preventScroll: true });
      card.scrollIntoView({ block: 'nearest' });
    } else {
      $('evidenceList').scrollTop = 0;
    }
  }

  function toggleEvidence(turn) {
    if (state.evidenceTurn === turn.id) closeEvidence();
    else openEvidence(turn);
  }

  function closeEvidence() {
    state.evidenceTurn = null;
    $('evidence').hidden = true;
    document.querySelectorAll('.turn.selected').forEach((t) => t.classList.remove('selected'));
  }

  function renderEvidence(ev) {
    const percent = Math.round(Math.min(1, Math.max(0, ev.score)) * 100);
    const text = el('div', { class: 'passage-text' }, unwrapLines(ev.chunk));
    return el('article', { class: 'passage', id: `passage-${ev.citation_id}`, tabindex: '-1' },
      el('header', {},
        el('span', { class: 'passage-no' }, String(ev.citation_id)),
        el('div', { class: 'passage-source' },
          el('strong', {}, ev.source),
          el('span', {}, [pageLabel(ev), partitionName(ev.partition || 'default')].filter(Boolean).join(' · ')))),
      el('div', { class: 'score', title: 'Điểm do mô hình xếp hạng lại (reranker) chấm cho cặp câu hỏi và đoạn trích' },
        el('span', {}, 'Độ phù hợp'),
        el('span', { class: 'meter' }, el('span', { style: `width:${percent}%` })),
        el('span', { class: 'score-value' }, scoreText(ev.score))),
      text,
      el('div', { class: 'passage-actions' },
        el('button', { type: 'button', class: 'btn', onclick: () => openViewer(ev) }, icon('locate'), 'Xem vị trí trong tài liệu'),
        el('button', {
          type: 'button', class: 'link-btn expand', hidden: true,
          onclick: (e) => {
            const open = text.classList.toggle('expanded');
            e.target.textContent = open ? 'Thu gọn' : 'Xem toàn bộ';
          },
        }, 'Xem toàn bộ')));
  }

  // ------------------------------------------------------------- Vị trí trong tài liệu gốc
  async function openViewer(ev) {
    const body = $('viewerBody');
    $('viewerTitle').textContent = ev.source;
    $('viewerPlace').textContent = pageLabel(ev);
    body.replaceChildren(el('div', { class: 'loading' }, el('span', { class: 'spinner' }), 'Đang mở tài liệu'));
    $('viewer').showModal();
    $('viewerClose').focus();
    const request = (openViewer.latest = Symbol('request')); // bỏ qua kết quả của lần mở trước

    let place;
    try {
      place = await api('/api/documents/locate', {
        method: 'POST',
        json: { filename: ev.source, partition: ev.partition || 'default', page: ev.page, text: ev.chunk },
      });
    } catch (err) {
      if (request === openViewer.latest) body.replaceChildren(notice('error', 'Không mở được tài liệu', err.message));
      return;
    }
    if (request !== openViewer.latest) return;

    const parts = [];
    if (place.kind === 'pdf') {
      $('viewerPlace').textContent = `Trang ${place.page} trên ${place.page_count}`;
      if (!place.found) {
        parts.push(notice('warn', 'Chưa đánh dấu được vị trí chính xác',
          'Đoạn trích nằm trong trang này, thường là ở phần bảng biểu.'));
      }
      const image = el('img', { src: place.image, alt: `Trang ${place.page} của ${ev.source}` });
      const boxes = place.rects.map(([x, y, w, h]) => el('span', {
        class: 'page-mark', style: `left:${x * 100}%;top:${y * 100}%;width:${w * 100}%;height:${h * 100}%`,
      }));
      parts.push(el('div', { class: 'page' }, image, boxes));
      body.replaceChildren(...parts);
      await image.decode().catch(() => {});
    } else {
      $('viewerPlace').textContent = !place.found ? ''
        : place.position_percent < 5 ? 'Ở đầu tài liệu' : `Cách đầu tài liệu khoảng ${place.position_percent}%`;
      if (!place.found) {
        parts.push(notice('warn', 'Không tìm thấy đoạn này trong tệp hiện tại',
          'Có thể tài liệu đã được thay bằng bản khác. Dưới đây là đoạn trích lúc trả lời.'));
      }
      parts.push(el('div', { class: 'text-page' }, place.before, el('mark', {}, place.match), place.after));
      body.replaceChildren(...parts);
    }
    body.querySelector('.page-mark, mark')?.scrollIntoView({ block: place.kind === 'pdf' ? 'center' : 'start' });
  }

  function resizeQuestion() {
    const box = $('question');
    box.style.height = 'auto';
    box.style.height = `${Math.min(box.scrollHeight, 180)}px`;
  }

  // ------------------------------------------------------------- Tài liệu
  function renderPartitions() {
    $('partitionList').replaceChildren(...state.partitions.map((p) => el('li', {},
      el('button', {
        type: 'button', class: 'partition', 'aria-current': p.id === state.partition ? 'true' : null,
        onclick: () => { state.partition = p.id; renderPartitions(); renderDocuments(); },
      }, icon(p.is_all ? 'stack' : 'folder'), el('span', { class: 'partition-name' }, partitionName(p.id)),
        el('span', { class: 'count' }, number(p.file_count))))));

    const current = state.partitions.find((p) => p.id === state.partition);
    $('docsTitle').textContent = partitionName(state.partition);
    $('docsSummary').textContent = current
      ? `${number(current.file_count)} tệp, ${number(current.vector_count)} đoạn đã lập chỉ mục` : '';
    $('deletePartitionBtn').hidden = !current || current.is_all || current.is_default;
    $('uploadTarget').textContent = `Tệp sẽ vào phân vùng ${partitionName(uploadPartition())}`;
  }

  const uploadPartition = () => (state.partition === 'all' ? 'default' : state.partition);

  function renderDocuments() {
    const keyword = $('docSearch').value.trim().normalize('NFC').toLowerCase();
    const inPartition = state.documents.filter((d) => state.partition === 'all' || d.partition === state.partition);
    const docs = inPartition.filter((d) => d.name.normalize('NFC').toLowerCase().includes(keyword));

    document.querySelector('.docs-table').hidden = docs.length === 0;
    document.querySelector('.search').hidden = inPartition.length === 0;
    $('docsEmpty').hidden = docs.length > 0;
    $('docsEmpty').textContent = inPartition.length === 0
      ? 'Phân vùng này chưa có tài liệu.' : `Không có tệp nào khớp “${$('docSearch').value.trim()}”.`;

    $('docRows').replaceChildren(...docs.map((doc) => el('tr', {},
      el('td', { class: 'cell-name' },
        el('span', { class: 'ext' }, doc.extension.replace('.', '').toUpperCase()), el('span', { class: 'doc-name' }, doc.name)),
      el('td', { class: 'cell-part' }, partitionName(doc.partition)),
      el('td', { class: 'num' }, fileSize(doc.size_kb)),
      el('td', { class: 'cell-date' }, dateTime(doc.modified_time)),
      el('td', {}, el('span', { class: `status ${doc.is_indexed ? 'ok' : 'wait'}` }, doc.is_indexed ? 'Đã lập chỉ mục' : 'Chưa lập chỉ mục')),
      el('td', { class: 'cell-action' }, el('button', {
        type: 'button', class: 'icon-btn danger', 'aria-label': `Xóa ${doc.name}`, title: 'Xóa tài liệu', onclick: () => confirmDeleteDoc(doc),
      }, icon('trash'))))));
  }

  function confirmDeleteDoc(doc) {
    openDialog({
      title: 'Xóa tài liệu?',
      text: `“${doc.name}” trong phân vùng ${partitionName(doc.partition)} sẽ bị xóa khỏi máy chủ và chỉ mục. Không thể hoàn tác.`,
      ok: 'Xóa tài liệu',
      danger: true,
      onOk: async () => {
        await api(`/api/documents/${encodeURIComponent(doc.name)}?partition=${encodeURIComponent(doc.partition)}`, { method: 'DELETE' });
        toast(`Đã xóa ${doc.name}`);
        await refresh();
      },
    });
  }

  function confirmDeletePartition() {
    const name = state.partition;
    const count = state.partitions.find((p) => p.id === name)?.file_count ?? 0;
    openDialog({
      title: `Xóa phân vùng ${name}?`,
      text: count ? `${number(count)} tệp bên trong cũng bị xóa. Không thể hoàn tác.` : 'Phân vùng này đang trống.',
      ok: 'Xóa phân vùng',
      danger: true,
      onOk: async () => {
        await api(`/api/partitions/${encodeURIComponent(name)}`, { method: 'DELETE' });
        toast(`Đã xóa phân vùng ${name}`);
        state.partition = 'all';
        await refresh();
      },
    });
  }

  function createPartition() {
    openDialog({
      title: 'Tạo phân vùng',
      ok: 'Tạo phân vùng',
      input: true,
      onOk: async (name) => {
        if (!name) throw new Error('Hãy nhập tên phân vùng');
        await api('/api/partitions', { method: 'POST', json: { name } });
        state.partition = name;
        toast(`Đã tạo phân vùng ${name}`);
        await refresh();
      },
    });
  }

  /** Gửi một tệp bằng XHR vì fetch không báo tiến độ tải lên. */
  function sendFile(file, partition, onProgress) {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append('files', file);
      form.append('partition', partition);
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/documents/upload');
      xhr.responseType = 'json';
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
      xhr.onload = () => (xhr.status < 300 ? resolve(xhr.response)
        : reject(new Error(errorDetail(xhr.response, `Máy chủ báo lỗi ${xhr.status}`))));
      xhr.onerror = () => reject(new Error('Mất kết nối khi tải lên'));
      xhr.send(form);
    });
  }

  async function uploadFiles(fileList) {
    const files = [...fileList];
    if (!files.length) return;
    if (state.uploading) {
      toast('Hãy chờ lượt tải lên hiện tại hoàn tất', 'error');
      return;
    }
    state.uploading = true;
    const partition = uploadPartition();
    const rows = files.map((file) => {
      const status = el('span', { class: 'upload-status' }, 'Đang chờ');
      const row = el('li', { class: 'upload' }, el('span', { class: 'upload-name' }, file.name), status);
      return { file, row, set: (text, kind = '') => { status.textContent = text; row.className = `upload ${kind}`; } };
    });
    $('uploads').replaceChildren(...rows.map((r) => r.row));

    let failed = 0;
    for (const { file, set } of rows) {
      if (!EXTENSIONS.includes(file.name.split('.').pop().toLowerCase())) {
        set('Chỉ hỗ trợ PDF, DOCX và TXT', 'error');
        failed += 1;
        continue;
      }
      set('Đang tải lên', 'busy');
      try {
        const res = await sendFile(file, partition, (ratio) => {
          set(ratio < 1 ? `Đang tải lên ${Math.round(ratio * 100)}%` : 'Đang lập chỉ mục', 'busy');
        });
        set(`Đã lập chỉ mục ${number(res.new_chunks)} đoạn`, 'ok');
      } catch (err) {
        set(err.message, 'error');
        failed += 1;
      }
    }
    state.uploading = false;
    await refresh();
    if (!failed) {
      toast(`Đã nạp ${number(files.length)} tệp vào ${partitionName(partition)}`);
      setTimeout(() => { if (!state.uploading) $('uploads').replaceChildren(); }, 6000);
    }
  }

  // ------------------------------------------------------------- Cấu hình
  function facts(target, rows) {
    target.replaceChildren(...rows.map(([label, value]) => el('div', {}, el('dt', {}, label), el('dd', {}, String(value)))));
  }

  function setRange(input, value) {
    // Giá trị trong .env có thể nằm ngoài khoảng mặc định của thanh trượt.
    input.min = Math.min(input.min, value);
    input.max = Math.max(input.max, value);
    input.value = value;
  }

  function renderConfig() {
    const s = state.stats;
    if ($('saveConfigBtn').disabled) { // không ghi đè giá trị người dùng đang chỉnh dở
      setRange($('chunkSize'), s.chunk_size);
      setRange($('chunkOverlap'), s.chunk_overlap);
      updateRangeLabels();
    }
    facts($('indexFacts'), [
      ['Tệp tài liệu', number(s.raw_files_count)],
      ['Chưa lập chỉ mục', number(state.documents.filter((d) => !d.is_indexed).length)],
      ['Vector trong Qdrant', number(s.vector_count)],
      ['Đoạn trong BM25', number(s.bm25_count)],
    ]);
  }

  function updateRangeLabels() {
    $('chunkSizeOut').textContent = `${number($('chunkSize').value)} ký tự`;
    $('chunkOverlapOut').textContent = `${number($('chunkOverlap').value)} ký tự`;
  }

  async function saveConfig(e) {
    e.preventDefault();
    const button = $('saveConfigBtn');
    button.disabled = true;
    try {
      await api('/api/config', {
        method: 'POST',
        json: { chunk_size: Number($('chunkSize').value), chunk_overlap: Number($('chunkOverlap').value) },
      });
      toast('Đã lưu cấu hình');
      await refresh();
    } catch (err) {
      button.disabled = false;
      toast(err.message, 'error');
    }
  }

  async function runIndexing(button, path, busyText, describe) {
    const buttons = [$('incrementalBtn'), $('rebuildBtn')];
    const label = button.textContent;
    buttons.forEach((b) => { b.disabled = true; });
    button.textContent = busyText;
    try {
      toast(describe(await api(path, { method: 'POST' })));
      await refresh();
    } catch (err) {
      toast(err.message, 'error');
    } finally {
      button.textContent = label;
      buttons.forEach((b) => { b.disabled = false; });
    }
  }

  // ------------------------------------------------------------- Gắn sự kiện
  $('composer').addEventListener('submit', (e) => {
    e.preventDefault();
    if (state.pending) state.pending.controller.abort();
    else ask();
  });
  $('question').addEventListener('keydown', (e) => {
    // isComposing: Enter đang dùng để chốt chữ của bộ gõ tiếng Việt, chưa phải gửi.
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      ask();
    }
  });
  $('question').addEventListener('input', () => { resizeQuestion(); updateChatChrome(); });
  $('newChatBtn').addEventListener('click', startChat);
  $('historyBtn').addEventListener('click', () => { $('history').classList.add('open'); $('historyClose').focus(); });
  $('historyClose').addEventListener('click', closeHistory);
  // Một tab khác vừa đổi lịch sử: lấy bản mới để lần lưu sau không ghi đè mất.
  window.addEventListener('storage', (e) => {
    if (e.key !== CHATS_KEY || state.pending) return;
    const saved = readChats().filter((c) => c.id !== state.chat.id);
    state.chats = [state.chat, ...saved].sort((a, b) => b.time - a.time);
    renderHistory();
  });
  $('evidenceClose').addEventListener('click', closeEvidence);
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || $('dialog').open || $('viewer').open) return;
    if ($('history').classList.contains('open')) closeHistory();
    else if (!$('evidence').hidden) closeEvidence();
  });

  $('newPartitionBtn').addEventListener('click', createPartition);
  $('deletePartitionBtn').addEventListener('click', confirmDeletePartition);
  $('docSearch').addEventListener('input', renderDocuments);
  $('fileInput').addEventListener('change', (e) => {
    uploadFiles(e.target.files);
    e.target.value = ''; // cho phép chọn lại đúng tệp vừa rồi
  });

  // Thả tệp ở bất kỳ đâu trên trang Tài liệu đều được; nơi khác thì chặn trình duyệt mở tệp.
  let dragDepth = 0;
  const setDragging = (on) => $('dropzone').classList.toggle('dragging', on);
  window.addEventListener('dragenter', () => { dragDepth += 1; setDragging(true); });
  window.addEventListener('dragleave', () => { dragDepth -= 1; if (dragDepth <= 0) { dragDepth = 0; setDragging(false); } });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    setDragging(false);
    if (!$('view-tai-lieu').hidden) uploadFiles(e.dataTransfer.files);
  });

  for (const id of ['chunkSize', 'chunkOverlap']) {
    $(id).addEventListener('input', () => { updateRangeLabels(); $('saveConfigBtn').disabled = false; });
  }
  $('configForm').addEventListener('submit', saveConfig);
  $('incrementalBtn').addEventListener('click', (e) => runIndexing(e.currentTarget, '/api/index/incremental', 'Đang nạp',
    (r) => (r.new_files ? `Đã nạp ${number(r.new_files)} tệp, ${number(r.new_chunks)} đoạn` : 'Mọi tệp đều đã có trong chỉ mục')));
  $('rebuildBtn').addEventListener('click', (e) => {
    const button = e.currentTarget;
    openDialog({
      title: 'Lập lại toàn bộ chỉ mục?',
      text: 'Hệ thống xóa chỉ mục cũ và đọc lại mọi tài liệu. Việc này có thể mất vài phút, kết quả tìm kiếm sẽ thiếu cho đến khi xong.',
      ok: 'Lập lại chỉ mục',
      onOk: () => {
        runIndexing(button, '/api/index/rebuild', 'Đang lập lại',
          (r) => `Đã lập lại ${number(r.chunks_indexed)} đoạn trong ${decimal(r.duration_seconds, 1)} giây`);
      },
    });
  });

  $('viewerClose').addEventListener('click', () => $('viewer').close());
  $('viewer').addEventListener('click', (e) => { if (e.target === $('viewer')) $('viewer').close(); });
  $('dialogCancel').addEventListener('click', () => $('dialog').close());
  $('reconnectBtn').addEventListener('click', refresh);
  $('themeBtn').addEventListener('click', () => {
    const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('theme', theme); } catch { /* chỉ mất phần ghi nhớ */ }
  });
  window.addEventListener('hashchange', showView);

  loadChats();
  renderTurns();
  renderHistory();
  showView();
})();
