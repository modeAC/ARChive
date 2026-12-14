(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const dialog = byId("reader");
  const viewport = byId("readerViewport");
  const body = byId("readerContent");
  const tabs = byId("readerTabs");
  const footer = byId("readerFoot");
  const wordActions = byId("readerWordActions");
  const collectionPane = byId("readerCollection");
  const collectionToggle = byId("readerCollectionToggle");
  const collectionTree = byId("readerCollectionTree");
  const narrowEditor = matchMedia("(max-width: 760px)");
  const status = byId("readerStatus");
  const H = "/api/history";
  const date = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"});
  const when = value => value ? date.format(new Date(value)) : "";
  const enc = encodeURIComponent;
  const docURL = id => H + "/documents/" + enc(id);
  const revURL = (id, rev) => docURL(id) + "/revisions/" + enc(rev);
  const editableMarkdown = () => !s.item?.trashed && (s.context?.kind === "page" || /\.md$/i.test(s.path || ""));
  const isWord = () => /\.docx$/i.test(s.path || "");
  const editable = () => editableMarkdown() || (isWord() && s.context?.can_edit_docx !== false && !s.item?.trashed);
  const editLabel = () => isWord() ? "Edit DOCX" : "Edit Markdown";
  const liveURL = path => "/api/document?" + new URLSearchParams({path});
  const citeURL = id => "/history/citations/" + enc(id);
  const citeAPI = id => H + "/citations/" + enc(id);
  let s, opener, openerPath, poll, lastPin, mobileCollectionOpen = false;

  function el(tag, text, cls) {
    const e = document.createElement(tag);
    if (text != null) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  }
  function group(cls, ...children) {
    const e = el("div", null, cls);
    e.append(...children.filter(Boolean));
    return e;
  }
  function heading(text, level = 3) {
    const e = el("h" + level, text);
    e.tabIndex = -1;
    return e;
  }
  function button(label, action, cls) {
    const b = el("button", label, cls);
    b.type = "button";
    b.onclick = action;
    return b;
  }
  function link(label, href) {
    const a = el("a", label);
    a.href = href;
    return a;
  }
  function field(label, input) {
    const l = el("label", label, "rd-field");
    l.append(input);
    return l;
  }
  function focus(e) { e?.focus({preventScroll: true}); }
  function dirty(state = s) {
    const d = state?.draft;
    return !!d?.restoredFrom || !!state?.word?.generation || !!d && (d.title !== d.initialTitle || d.markdown !== d.initialMarkdown ||
      d.tagsText !== d.initialTags || d.folderText !== d.initialFolder);
  }
  function hasDraft(state = s) {
    for (let view = state; view; view = view.back) if (dirty(view)) return true;
    return false;
  }
  function session(opts = {}) {
    return {opts, path: opts.path, view: "read", request: 0, operations: {}, refs: [],
      revisions: [], message: "", folder: opts.folder || [], tags: opts.tags || [], scrolls: {}};
  }
  function show(next, trigger) {
    if (!dialog.open) {
      opener = trigger || document.activeElement;
      openerPath = next.path;
      dialog.showModal();
    }
    clearTimeout(poll);
    const reachable = new Set();
    for (let state = next; state; state = state.back) reachable.add(state);
    for (let state = s; state; state = state.back) {
      if (!state.word || state === next) continue;
      if (reachable.has(state)) state.word.frame.hidden = true;
      else state.word.dispose();
    }
    s = next;
    viewport.scrollTop = 0;
    draw();
    focus(byId("readerName"));
  }
  function closeNow() {
    clearTimeout(poll);
    for (let state = s; state; state = state.back) state.word?.dispose();
    body.replaceChildren();
    wordActions.replaceChildren();
    collectionTree.replaceChildren();
    mobileCollectionOpen = false;
    s = null;
    dialog.close();
    if (editorTab) window.close();
    if (opener?.isConnected) focus(opener);
    else if (!window.archiveCollection?.focusItem(openerPath)) focus(byId("workspace"));
  }
  function confirmExit(fn) {
    if (s?.busy) return;
    if (!hasDraft()) return fn();
    panel("Discard unsaved changes?", box => {
      box.append(el("p", "Your current draft will be lost."),
        group("rd-actions", button("Keep editing", dismiss, "primary"), button("Discard draft", fn)));
    });
  }
  function closeReader() {
    if (s?.back) return dirty(s) ? confirmExit(goBack) : goBack();
    confirmExit(closeNow);
  }
  byId("closeReader").onclick = closeReader;
  dialog.addEventListener("cancel", e => {
    e.preventDefault();
    if (s?.busy) return;
    if (s?.panel) dismiss();
    else closeReader();
  });
  window.addEventListener("beforeunload", e => {
    if (hasDraft()) { e.preventDefault(); e.returnValue = ""; }
  });
  function announce(msg) {
    s.message = msg;
    status.textContent = msg;
  }
  function keyOp(kind, url, payload) {
    const signature = JSON.stringify([url, payload]);
    const old = s.operations[kind];
    if (!old || old.signature !== signature)
      s.operations[kind] = {signature, id: crypto.randomUUID()};
    return s.operations[kind].id;
  }
  function getWindow(url, params = {}) {
    const query = new URLSearchParams({view: "window", ...params});
    return api(url + (url.includes("?") ? "&" : "?") + query);
  }
  function windowedRevision(record, url, window = record) {
    return {...record, passages: window.rows, passageWindow: window, passageURL: url};
  }
  async function pagePassages(direction) {
    const state = s, live = liveReading(), request = ++state.request;
    const window = live ? state.live : state.rev.passageWindow;
    const url = live ? liveURL(state.path) : state.rev.passageURL;
    try {
      let result;
      try {
        result = await getWindow(url, {
          [direction === "next" ? "after" : "before"]: window[direction],
          generation: window.generation
        });
      } catch (err) {
        if (!live || err.code !== "stale_window") throw err;
        result = await getWindow(url, {anchor: window[direction]});
      }
      if (s !== state || state.request !== request) return;
      if (live) state.live = result;
      else state.rev = windowedRevision(state.rev, url, result);
      draw();
      const list = byId("passages");
      list.tabIndex = -1;
      list.scrollIntoView({block: "start"});
      focus(list);
    } catch (err) { if (s === state && state.request === request) announce(err.message); }
  }
  async function load(options, trigger, back) {
    const state = session(options);
    state.back = back;
    state.view = "loading";
    show(state, trigger);
    const opts = options;
    const refs = Object.values(opts.evidence_refs || {}).filter(Boolean);
    const ref = opts.evidence_ref || refs[0];
    try {
      const frozenURL = opts.citation ? citeAPI(opts.citation) : ref ? H + "/evidence/" + enc(ref) : null;
      const frozen = frozenURL ? await getWindow(frozenURL) : null;
      if (s !== state) return;
      state.path = frozen?.path || opts.path;
      state.frozen = frozen;
      state.frozenURL = frozenURL;
      state.citation = opts.citation ? frozen : null;
      state.refs = frozen ? [frozen.evidence_ref, ...refs] : [];
      const item = opts.folder ? opts : window.archiveCollection?.find(state.path);
      const [ctx, live, collection] = await Promise.allSettled([
        api(H + "/context?" + new URLSearchParams({path: state.path, view: "reader"})),
        api(liveURL(state.path) + "&view=meta"),
        item || api("/api/collection/item?" + new URLSearchParams({path: state.path}))
      ]);
      if (s !== state) return;
      if (ctx.status === "rejected" && !frozen && live.status === "rejected") throw ctx.reason;
      state.context = ctx.value || (frozen ? {state: "tracked", id: frozen.document,
        head: frozen.head, kind: frozen.kind, title: frozen.title} : {state: "unknown"});
      state.live = live.value;
      state.liveError = live.reason;
      state.contextError = ctx.reason;
      if (collection.value) {
        state.item = collection.value;
        state.folder = collection.value.folder || [];
        state.tags = collection.value.tags || [];
      }
      const c = state.context;
      // Positional hits from an old index are live observations, even on a now-tracked file.
      state.legacy = !frozen && c.kind !== "page" && !!opts.chunks?.filter(Boolean).length;
      if (opts.edit && editable()) {
        try {
          await openWorkingCopy();
          if (s !== state) return;
          draw();
          focus(byId("rdTitle"));
          return;
        } catch (err) {
          if (s !== state) return;
          state.message = err.message;
          if (err.code === "docx_read_only") c.can_edit_docx = false;
        }
      }
      if (c.state === "tracked") {
        const revisionId = frozen?.revision || c.head;
        const url = revURL(c.id, revisionId);
        const [revs, r] = await Promise.all([
          api(docURL(c.id) + "/revisions"), frozen || state.legacy ? api(url + "?view=meta") : getWindow(url)
        ]);
        if (s !== state) return;
        state.revisions = revs;
        state.rev = windowedRevision(r, frozenURL || url, frozen || r);

      } else if (!state.live) throw state.liveError || new Error("Document unavailable.");
      if (!state.rev || state.legacy || (!frozen && !state.rev.extraction && c.kind === "source")) {
        const anchor = opts.chunks?.find(Boolean);
        state.live = await getWindow(liveURL(state.path), anchor ? {anchor} : {});
        if (s !== state) return;
      }
      if (!state.draft) state.view = opts.citation ? "revision" : "read";
      draw();
      if (opts.comparison && state.rev) await compare(opts.comparison.from, opts.comparison.to);
      if (s !== state) return;
      if (frozen || state.legacy) scrollMatch();
      if (state.draft) focus(byId("rdTitle"));
    } catch (err) {
      if (s !== state) return;
      state.view = "error";
      state.error = (opts.citation ? "This citation is unavailable in this archive. " : "") + err.message;
      state.retry = () => load(opts, trigger, back);
      draw();
    }
  }
  function open(opts, trigger) {
    if (s?.busy) return;
    const start = () => load(opts, trigger);
    if (dialog.open && hasDraft()) confirmExit(start); else start();
  }
  function goBack() {
    if (s.busy) return;
    const old = s.back;
    if (!old) return;
    show(old);
    viewport.scrollTop = old.backScroll || 0;
    if (old.draft && !old.preview) restoreCaret();
    else focus(body.querySelector('a[href="' + citeURL(old.openCitation) + '"]') || byId("readerName"));
  }
  function followCitation(id, trigger) {
    if (!dialog.open) return open({citation: id}, trigger);
    s.backScroll = viewport.scrollTop;
    s.openCitation = id;
    return load({citation: id}, trigger, s);
  }
  function citationId(value) {
    try {
      const u = new URL(value, location.origin);
      const match = /^\/history\/citations\/([\w-]+)$/.exec(u.pathname);
      return u.origin === location.origin && !u.username && !u.password && !u.search && !u.hash && match?.[1];
    } catch { return null; }
  }
  function inlineMarkdown(target, value) {
    // Only generated DOM nodes can introduce markup. Links resolve to local saved citations.
    const tokens = /\[([^\[\]\n]+)\]\(([^()\n]+)\)|\*\*([^*\n]+)\*\*|`([^`\n]+)`|\*([^*\n]+)\*/g;
    let i = 0;
    for (const m of value.matchAll(tokens)) {
      target.append(value.slice(i, m.index));
      if (m[1]) {
        const id = citationId(m[2]);
        if (id) {
          const a = link(m[1], citeURL(id));
          a.onclick = e => {
            if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
            e.preventDefault(); followCitation(id, a);
          };
          target.append(a);
        } else target.append(m[0]);
      } else target.append(m[3] ? el("strong", m[3]) : m[4] ? el("code", m[4]) : el("em", m[5]));
      i = m.index + m[0].length;
    }
    target.append(value.slice(i));
  }
  function markdown(value) {
    const fragment = document.createDocumentFragment();
    let paragraph, list, code;
    for (const line of value.split(/\r?\n/)) {
      if (/^```/.test(line)) {
        if (code) code = null;
        else { const pre = el("pre"); code = el("code"); pre.append(code); fragment.append(pre); }
        paragraph = list = null;
      } else if (code) code.append(line + "\n");
      else if (!line.trim()) paragraph = list = null;
      else if (/^#{1,6} /.test(line)) {
        const [prefix] = line.match(/^#+ /);
        const h = el("h" + Math.min(prefix.length + 1, 6));
        inlineMarkdown(h, line.slice(prefix.length));
        fragment.append(h); paragraph = list = null;
      } else if (/^[-*] /.test(line)) {
        if (!list) { list = el("ul"); fragment.append(list); }
        const li = el("li"); inlineMarkdown(li, line.slice(2)); list.append(li); paragraph = null;
      } else {
        if (!paragraph) { paragraph = el("p"); fragment.append(paragraph); }
        else paragraph.append("\n");
        inlineMarkdown(paragraph, line); list = null;
      }
    }
    return fragment;
  }
  function panel(title, fill) {
    s.panelReturn = document.activeElement?.textContent;
    s.panelScroll = viewport.scrollTop;
    s.panel = {title, fill};
    draw(); viewport.scrollTop = 0;
    focus(body.querySelector("input:not([readonly]), h3"));
  }
  function dismiss() {
    s.panel = null;
    draw();
    viewport.scrollTop = s.panelScroll || 0;
    const prior = [...dialog.querySelectorAll("button,a")].find(b => b.textContent === s.panelReturn);
    focus(prior || byId("readerName"));
  }
  function returnLink() {
    return s.back && button(s.back.draft ? "Back to draft" : "Back to document", goBack, "rd-text");
  }
  function renderHeader() {
    const c = s.context || {}, draft = s.view === "editor", page = (draft && !s.word) || c.kind === "page";
    const title = draft ? (s.word ? s.word.current.title : s.draft.base ? editLabel() : "New Document") :
      s.rev?.title || c.title || s.opts.title || (s.path || "").split(/[\\/]/).pop() || "Saved citation";
    byId("readerName").textContent = title;
    byId("readerFormat").textContent = s.word ? "DOCX" : page ? "MD" : (title.match(/\.([\w]{1,6})$/)?.[1] || "DOC").toUpperCase();
    byId("readerKind").textContent = page ? "Markdown document" : "Imported source";
    const historyView = ["history", "revision", "compare"].includes(s.view);
    byId("readerPath").textContent = draft ? (c.disk_path || ["Collection", ...s.draft.folderText.split("/").filter(Boolean)].join(" / ")) :
      historyView ? "Viewing revision " + s.rev.ordinal + " · " + when(s.rev.created_at) :
        c.kind === "page" ? ["Collection", ...s.folder].join(" / ") : s.path || "";
    byId("closeReader").textContent = s.back ? (s.back.draft ? "Back to draft" : "Back to document") : draft ? "Close editor" : "Close reader";
    byId("closeReader").disabled = !!s.busy;
  }
  function draw() {
    clearTimeout(poll);
    if (!s || !dialog.open) return;
    dialog.dataset.wordWorkspace = String(s.view === "editor" && !!s.word);
    collectionPane.hidden = dialog.dataset.wordWorkspace !== "true" || !!s.panel;
    renderHeader();
    tabs.replaceChildren(); body.replaceChildren(); footer.replaceChildren(); wordActions.replaceChildren();
    status.textContent = s.message || "";
    body.className = "";
    if (s.word) s.word.frame.hidden = !!s.panel || s.view !== "editor";
    if (s.panel) {
      const box = group("rd-panel", button("Back", dismiss, "rd-text"), heading(s.panel.title));
      s.panel.fill(box); body.append(box);
    } else if (s.view === "loading") body.append(el("p", "Loading document…", "rd-placeholder"));
    else if (s.view === "error") body.append(group("rd-panel", heading("Document unavailable"),
      el("p", s.error), button("Try again", s.retry), returnLink()));
    else if (s.view === "editor" && s.word) renderWordEditor();
    else if (s.view === "editor") renderEditor();
    else {
      renderTabs();
      if (s.view === "read") renderRead();
      else renderHistory();
      renderFooter();
    }
    tabs.hidden = !tabs.childElementCount;
    footer.hidden = !footer.childElementCount;
    wordActions.hidden = !wordActions.childElementCount;
    body.inert = !!s.busy;
    tabs.inert = !!s.busy;
    footer.inert = !!s.busy;
    wordActions.inert = !!s.busy;
    if (!s.busy && !s.panel && ["read", "revision", "history"].includes(s.view)) watchIndex();
  }
  function renderTabs() {
    const source = s.context.kind !== "page";
    const read = button(source ? "Passage" : "Page", () => {
      s.request++; s.view = "read"; s.message = ""; draw();
      viewport.scrollTop = s.scrolls.read || 0; focus(tabs.lastElementChild || tabs.firstChild);
    });
    if (s.view === "read") read.setAttribute("aria-current", "page");
    tabs.append(read);
    if (s.context.state === "tracked") {
      const history = button("History", openHistory);
      if (s.view !== "read") history.setAttribute("aria-current", "page");
      tabs.append(history);
    }
  }
  const origin = r => ({create: "Created", save: "Edited", restore: "Restored", import: r.ordinal === 1 ? "First capture" : "Reimport"})[r.origin] || r.origin;
  const ord = id => s.revisions.find(r => r.id === id)?.ordinal || "…";
  const liveReading = () => s.view === "read" && (!s.rev || s.legacy || (!s.frozen && !s.rev.extraction && s.context.kind === "source"));
  function readHeading() {
    if (liveReading()) return "Indexed passages";
    if (s.citation && s.rev.id === s.citation.revision) return "Saved citation";
    return s.refs.length ? "Saved passage" : "Saved revision";
  }
  function organization() {
    const box = group("rd-block", heading("Organization", 4),
      el("small", "Collection folder"), el("p", ["Collection", ...s.folder].join(" / ")),
      el("small", "Tags"));
    box.append(s.tags?.length ? group("rd-tags", ...s.tags.map(t => el("span", t))) : el("p", "No tags"));
    if (s.path && !s.item?.trashed) {
      box.append(group("rd-actions", button("Move…", () => organize("folder"), "rd-text"),
        button("Edit tags", () => organize("tags"), "rd-text")));
      if (s.undoMove) box.append(button("Undo move", () => changeOrganization(s.undoMove.item, "folder", s.undoMove.folder, true)));
    }
    return box;
  }
  async function organize(key) {
    const state = s, n = ++s.request;
    announce("Loading organization…");
    try {
      const data = await api("/api/collection");
      if (s !== state || n !== s.request) return;
      const item = data.items.find(i => i.path === s.path);
      if (!item || item.trashed) { announce("Restore this file from Trash to organize it."); return; }
      s.item = item; s.folder = item.folder; s.tags = item.tags; s.message = "";
      panel(key === "folder" ? "Move to folder" : "Edit tags", box => {
        if (key === "folder") {
          const dest = el("select");
          for (const folder of data.folders) {
            const opt = el("option", ["Collection", ...folder].join(" / "));
            opt.value = JSON.stringify(folder);
            opt.selected = opt.value === JSON.stringify(item.folder);
            dest.append(opt);
          }
          box.append(field("Destination folder", dest), button("Move document",
            () => changeOrganization(item, key, JSON.parse(dest.value)), "primary"));
        } else {
          const tags = el("input"); tags.value = item.tags.join(", ");
          box.append(field("Document tags (comma-separated)", tags), button("Apply tags",
            () => changeOrganization(item, key, tags.value.split(",").map(v => v.trim()).filter(Boolean)), "primary"));
        }
      });
    } catch (err) { if (s === state && n === s.request) announce(err.message); }
  }
  function changeOrganization(item, key, value, undo = false) {
    if (JSON.stringify(item[key]) === JSON.stringify(value)) { dismiss(); return; }
    return write("organize", "/api/collection/items/" + enc(item.id), {base: item.version, [key]: value},
      "Saving organization…", result => {
        s.item = result; s.folder = result.folder; s.tags = result.tags;
        s.undoMove = key === "folder" && !undo ? {item: result, folder: item.folder} : null;
        if (s.draft) {
          s.draft.folderText = s.draft.initialFolder = result.folder.join("/");
          s.draft.tagsText = s.draft.initialTags = result.tags.join(", ");
        }
        s.message = key === "tags" ? "Tags saved." : undo ? "Move undone." : "Moved to " + ["Collection", ...result.folder].join(" / ") + ".";
        s.panel = null; draw(); window.archiveCollection?.refresh();
      }, err => {
        if (err.code !== "stale_metadata") return false;
        s.undoMove = null;
        s.message = "This file’s organization changed. Review its current details.";
        panel("Organization changed", box => box.append(button("Review latest details", () => organize(key))));
        return true;
      });
  }
  function searchState() {
    const c = s.context, r = s.rev;
    if (!r) return null;
    const box = group("rd-index");
    const index = r.id === c.head ? c.index_status : r.index_status;
    if (index === "failed" || r.extraction_status === "failed") {
      box.append(el("p", "Revision saved. Search update failed."), r.error ? el("small", r.error) : "",
        button("Retry indexing", () => retryIndex(r.id)));
    } else if (index === "deferred") {
      box.append(el("p", "Search uses the existing index."),
        button("Index this revision", () => retryIndex(r.id)));
    } else if (["pending", "running"].includes(index) || !r.extraction) {
      if (index === "pending" && r.error) {
        box.append(el("p", "Revision saved. Search update is waiting."), el("small", r.error));
      } else box.append(el("p", "Updating search for revision " + r.ordinal + "…"));
    }
    if (r.id === c.head && c.indexed_revision && c.indexed_revision !== c.head)
      box.append(el("small", "Search currently uses revision " + ord(c.indexed_revision) + "."));
    return box.childElementCount ? box : null;
  }
  function wordTabLink() {
    const url = new URL("/", location.origin);
    url.searchParams.set("editWord", s.path);
    const tab = link("Edit in a new tab", url.pathname + url.search);
    tab.target = "_blank";
    tab.rel = "noopener";
    return tab;
  }
  function renderRead() {
    const live = liveReading(), source = s.context.kind !== "page";
    const content = group("rd-reading", el("small", readHeading(), "rd-eyebrow"));
    if (!live) content.append(heading("Revision " + s.rev.ordinal), el("p", when(s.rev.created_at) + " · " + origin(s.rev), "rd-meta"));
    const rows = live ? s.live?.rows || [] : s.rev.passages;
    if (!live && typeof s.rev.markdown === "string" && !s.refs.length) {
      content.append(group("rd-prose", s.rev.markdown ? markdown(s.rev.markdown) : el("p", "Empty document.")));
      if (rows.length) {
        const details = el("details"); details.append(el("summary", "Cite a saved passage"), passages(rows));
        content.append(details);
      }
    } else content.append(passages(rows));
    const info = group("rd-block", heading("Document history", 4));
    if (s.context.state === "tracked") {
      info.append(el("p", live ? "This result points to a live indexed passage." :
        "Viewing revision " + s.rev.ordinal + " of " + ord(s.context.head) + "."), button("Open history", openHistory));
      if (editable() && s.rev.id === s.context.head && !s.frozen) info.append(button(editLabel(), () => edit(), "primary"));
    } else if (s.context.state === "untracked") {
      info.append(el("p", "Save a copy of this file now. Future imports capture changes to this file."),
        button("Start history", track));
      if (editable()) info.append(button(editLabel(), () => edit(), "primary"));
    } else info.append(el("p", s.contextError?.message || "The source file must be available to start history."));
    if (isWord() && editable() && !s.frozen && (!s.rev || s.rev.id === s.context.head))
      info.append(wordTabLink());
    if (s.context.edit_reason) info.append(el("p", s.context.edit_reason, "rd-meta"));
    if (source) info.append(button("Create note", () => create({folder: s.folder, title: (s.context.title || s.opts.title || "") + " note"}, opener, s)));
    const side = group("rd-details", info, searchState(), organization());
    body.append(group("rd-two", content, side));
  }
  function locationLabel(loc) {
    if (!loc) return "";
    const page = loc.page_no ?? loc.page ?? loc.locations?.[0]?.page_no;
    return [loc.headings?.join?.(" / "), page != null && typeof page !== "object" ? "Page " + page : ""].filter(Boolean).join(" · ");
  }
  function passages(rows) {
    const list = el("div", null, "rd-passages"); list.id = "passages";
    if (!rows.length) list.append(el("p", !liveReading() && !s.rev?.extraction ?
      "Saved text will appear when extraction finishes." : "No passages in this document.", "rd-meta"));
    const window = liveReading() ? s.live : s.rev?.passageWindow;
    if (window?.previous) list.append(button("Previous passages", () => pagePassages("previous")));
    for (const row of rows) {
      const selected = row.evidence_ref ? s.refs.includes(row.evidence_ref) :
        s.opts.chunks?.includes(row.chunk_id);
      const wrap = group("rd-passage" + (selected ? " rd-selected" : ""));
      if (row.evidence_ref) wrap.dataset.ref = row.evidence_ref;
      const p = el("p", null, selected ? "selected" : "");
      p.append(el("span", [row.chunk_id, locationLabel(row.location)].filter(Boolean).join(" · "), "chunk"));
      const raw = el("span", null, "rd-raw");
      const mark = s.segments?.find(seg => seg.evidence_ref === row.evidence_ref) ||
        (s.citation && s.citation.evidence_ref === row.evidence_ref ? s.citation : null);
      if (mark) {
        const chars = Array.from(row.text);
        raw.append(chars.slice(0, mark.start).join(""), el("mark", chars.slice(mark.start, mark.end).join("")), chars.slice(mark.end).join(""));
      } else raw.textContent = row.text;
      p.append(raw); wrap.append(p);
      if (row.evidence_ref && row.text) {
        const pinButton = button("Copy citation link", () => pin(row, raw), "rd-text rd-pin");
        pinButton.setAttribute("aria-label", "Copy citation link for passage " + row.chunk_id);
        pinButton.title = "Select text in this passage, or copy the entire passage.";
        // Keep pointer selections intact while the citation control takes focus.
        pinButton.onmousedown = e => e.preventDefault();
        wrap.append(pinButton);
      }
      list.append(wrap);
    }
    if (window?.next) list.append(button("Next passages", () => pagePassages("next")));
    return list;
  }
  function scrollMatch() {
    body.querySelector(".rd-selected")?.scrollIntoView({block: "center"});
  }
  function selectedRange(row, raw) {
    const selection = window.getSelection();
    const chars = Array.from(row.text);
    if (!selection.rangeCount || selection.isCollapsed) return {start: 0, end: chars.length, quote: row.text};
    const range = selection.getRangeAt(0);
    if (!raw.contains(range.startContainer) || !raw.contains(range.endContainer))
      throw new Error("Select text within one passage, then use its Copy citation link button.");
    const prefix = range.cloneRange();
    prefix.selectNodeContents(raw); prefix.setEnd(range.startContainer, range.startOffset);
    const start = Array.from(prefix.toString()).length;
    const quote = range.toString();
    return {start, end: start + Array.from(quote).length, quote};
  }
  async function pin(row, raw) {
    let selection;
    try { selection = selectedRange(row, raw); }
    catch (err) { announce(err.message); return; }
    const payload = {evidence_ref: row.evidence_ref, ...selection};
    await write("pin", H + "/citations", payload, "Saving citation…", async result => {
      const id = result.citation;
      lastPin = {id, title: s.rev.title, ordinal: s.rev.ordinal, quote: payload.quote};
      const href = location.origin + citeURL(id), state = s;
      try {
        await navigator.clipboard.writeText(href);
        if (state === s) announce("Citation link copied.");
      } catch {
        if (state !== s) return;
        announce("Citation saved. Select and copy the link.");
        panel("Copy citation link", box => {
          const input = el("input"); input.value = href; input.readOnly = true;
          box.append(field("Local citation link", input), button("Done", dismiss));
          queueMicrotask(() => { if (input.isConnected) { input.focus(); input.select(); } });
        });
      }
    });
  }
  async function write(kind, url, payload, pending, success, failure, send) {
    if (s.busy) return;
    const state = s;
    const operationId = keyOp(kind, url, payload);
    state.busy = true;
    if (state.word) state.word.frame.inert = true;
    // Leave selections and editor contents mounted while awaiting the receipt.
    body.inert = tabs.inert = footer.inert = true; byId("closeReader").disabled = true;
    announce(pending);
    let result;
    try { result = send ? await send(operationId) : await api(url, {...payload, operation_id: operationId}); }
    catch (err) {
      if (s !== state) return;
      state.busy = false;
      if (state.word) state.word.frame.inert = false;
      body.inert = tabs.inert = footer.inert = false; byId("closeReader").disabled = false;
      if (failure && failure(err)) return;
      announce(err.message + " Try the action again.");
      return;
    }
    if (s !== state) return;
    state.busy = false;
    if (state.word) state.word.frame.inert = false;
    body.inert = tabs.inert = footer.inert = false; byId("closeReader").disabled = false;
    delete state.operations[kind];
    await success(result);
  }
  async function showCommit(result, message, edit = false) {
    const path = result.index_path || result.path;
    const next = load({path, edit}, opener, s.back);
    const state = s;
    window.archiveCollection?.refresh();
    await next;
    if (s !== state || s.view === "error") return;
    announce(message);
  }
  function track() {
    return write("track", H + "/track", {path: s.path}, "Starting history…",
      result => showCommit(result, "History started. Revision " + result.ordinal + " saved."));
  }
  function renderFooter() {
    const live = liveReading(), r = s.rev;
    const label = live ? "Live indexed passage" : r ? "Selected original · Revision " + r.ordinal : "";
    const actions = group("rd-actions");
    if (!live && r) {
      const saved = link("Download saved original", r.original_url);
      saved.setAttribute("download", ""); actions.append(saved);
    }
    if (s.context.kind !== "page" && s.live?.original) {
      const a = link("Open current file ↗", liveURL(s.path) + "&original=1");
      a.target = "_blank"; a.rel = "noopener"; a.id = "original"; actions.append(a);
    }
    footer.append(el("span", label, "rd-meta"), actions);
  }
  async function refreshIndex(revisionId) {
    const state = s, request = s.request;
    const [c, r] = await Promise.all([
      api(H + "/context?" + new URLSearchParams({path: state.path, view: "reader"})),
      api(revURL(state.context.id, revisionId) + "?view=meta")
    ]);
    if (s !== state || request !== s.request || s.rev?.id !== revisionId || s.panel || s.busy || s.draft) return;
    const changed = c.head !== s.context.head || c.index_status !== s.context.index_status ||
      c.indexed_revision !== s.context.indexed_revision || r.index_status !== s.rev.index_status ||
      r.extraction_status !== s.rev.extraction_status;
    if (changed) {
      const url = revURL(c.id, r.id);
      const [revs, passagePage] = await Promise.all([
        api(docURL(c.id) + "/revisions"),
        s.frozen?.revision === r.id || s.legacy ? null : getWindow(url)
      ]);
      if (s !== state || request !== s.request || s.panel || s.busy || s.draft) return;
      if (!window.getSelection().isCollapsed) { watchIndex(); return; }
      s.revisions = revs; s.context = c;
      s.rev = s.frozen?.revision === r.id ? {...s.rev, ...r, passages: s.rev.passages} :
        windowedRevision(r, url, passagePage || r);
      draw();
    } else watchIndex();
  }
  function watchIndex() {
    clearTimeout(poll);
    if (!s?.rev) return;
    const pending = ["pending", "running"];
    if (![s.rev.extraction_status, s.rev.index_status, s.context.index_status].some(value => pending.includes(value))) return;
    const state = s, rid = s.rev.id;
    poll = setTimeout(() => {
      if (s !== state || s.rev?.id !== rid || s.panel || s.draft || s.busy) return;
      refreshIndex(rid).catch(() => { if (s === state) watchIndex(); });
    }, 1500);
  }
  function retryIndex(revisionId) {
    return write("retry", revURL(s.context.id, revisionId) + "/retry", {}, "Retrying index…", async () => {
      s.message = "Index retry requested.";
      // A different member of a comparison may need the retry.
      if (s.view === "compare") { await compare(s.pair.from, s.pair.to); return; }
      if (s.rev.id !== revisionId) return chooseRevision(revisionId);
      try { await refreshIndex(revisionId); } catch (err) { announce(err.message); }
    });
  }
  async function openHistory() {
    const state = s, n = ++s.request;
    s.scrolls.read = viewport.scrollTop;
    announce("Loading revision history…");
    try {
      const [c, revs] = await Promise.all([api(H + "/context?" + new URLSearchParams({path: s.path})),
        api(docURL(s.context.id) + "/revisions")]);
      if (s !== state || n !== s.request) return;
      s.context = c; s.revisions = revs; s.view = "history"; s.message = "";
      draw(); viewport.scrollTop = s.scrolls.history || 0;
      focus(body.querySelector(".rd-history h3"));
    } catch (err) { if (s === state && n === s.request) announce(err.message); }
  }
  function closeHistoryList() {
    s.request++; s.scrolls.revision = viewport.scrollTop;
    s.view = "history"; draw(); viewport.scrollTop = s.scrolls.history || 0;
    focus(body.querySelector('.rd-row[aria-current]'));
  }
  async function chooseRevision(id) {
    const state = s, n = ++s.request;
    if (s.view === "history") s.scrolls.history = viewport.scrollTop;
    announce("Loading revision " + ord(id) + "…");
    try {
      const url = revURL(s.context.id, id);
      let r = await getWindow(url);
      if (s !== state || n !== s.request) return;
      r = id === s.frozen?.revision ? windowedRevision(r, s.frozenURL, s.frozen) : windowedRevision(r, url);
      s.rev = r; s.view = "revision"; s.legacy = false; s.segments = null;
      s.refs = id === s.frozen?.revision ? [s.frozen.evidence_ref, ...Object.values(s.opts.evidence_refs || {})] : [];
      s.latest = null; s.message = ""; s.scrolls.revision = 0;
      draw(); viewport.scrollTop = 0; focus(body.querySelector(".rd-detail h3"));
    } catch (err) { if (s === state && n === s.request) announce(err.message); }
  }
  function renderHistory() {
    const list = el("div", null, "rd-history"); list.append(heading("Revision history"));
    for (const r of s.revisions) {
      const b = button("", () => chooseRevision(r.id), "rd-row");
      const head = group("rd-row-head", el("strong", "Revision " + r.ordinal));
      if (r.id === s.context.head) head.append(el("span", "Latest", "rd-badge"));
      if (r.id === s.rev.id) {
        b.setAttribute("aria-current", "true");
        head.append(el("span", "Selected", "rd-badge"));
      }
      b.append(head, el("small", when(r.created_at)), el("small", origin(r)));
      list.append(b);
    }
    const detail = group("rd-detail");
    if (s.view === "compare") renderCompare(detail);
    else renderRevision(detail);
    body.append(group("rd-history-grid rd-mode-" + s.view, list, detail));
  }
  function renderRevision(box) {
    const r = s.rev, c = s.context;
    box.append(button("Back to revision history", closeHistoryList, "rd-text rd-mobile-back"),
      el("small", readHeading(), "rd-eyebrow"), heading("Revision " + r.ordinal),
      el("p", [when(r.created_at), origin(r), r.id === c.head ? "Latest revision" : "Latest is revision " + ord(c.head)].join(" · "), "rd-meta"));
    if (s.citation && r.id === s.citation.revision) box.append(citationQuote());
    const actions = group("rd-actions");
    if (s.citation) {
      if (s.citation.revision === r.id) actions.append(button("Find in latest", findLatest));
      else actions.append(button("Open cited passage · R" + s.citation.ordinal, () => chooseRevision(s.citation.revision)));
    }
    if (r.parent) actions.append(button("Compare with previous", () => compare(r.parent, r.id)));
    if (s.revisions.length > 1) actions.append(button("Choose revisions", choosePair, "rd-text"));
    if (r.id === c.head && editable()) actions.append(button(editLabel(), () => edit(), "primary"));
    if (r.id !== c.head && !s.item?.trashed && (editableMarkdown() || isWord()))
      actions.append(button("Restore in editor", () => edit(r)));
    if (actions.childElementCount) box.append(actions);
    if (!r.parent) box.append(el("p", "First saved revision", "rd-meta"));
    if (s.latest) renderLatest(box);
    const index = searchState(); if (index) box.append(index);
    if (typeof r.markdown === "string" && !s.refs.length) box.append(group("rd-prose", r.markdown ? markdown(r.markdown) : el("p", "Empty document.")));
    box.append(passages(r.passages));
  }
  function citationQuote() {
    return group("rd-quote", el("small", "Saved citation · Revision " + s.citation.ordinal), el("blockquote", s.citation.quote));
  }
  function choosePair() {
    panel("Choose revisions", box => {
      const from = el("select"), to = el("select");
      for (const select of [from, to]) for (const r of s.revisions) {
        const o = el("option", "Revision " + r.ordinal + " · " + when(r.created_at)); o.value = r.id; select.append(o);
      }
      from.value = s.view === "compare" ? s.pair.from : s.rev.parent || s.rev.id;
      to.value = s.view === "compare" ? s.pair.to : s.rev.parent ? s.rev.id : s.context.head;
      box.append(field("From revision", from), field("To revision", to),
        button("Compare revisions", () => { s.panel = null; compare(from.value, to.value); }, "primary"));
    });
  }
  async function compare(from, to) {
    const state = s, n = ++s.request;
    if (s.view !== "compare") s.scrolls.revision = viewport.scrollTop;
    announce("Comparing revisions…");
    try {
      const data = await api(docURL(s.context.id) + "/compare?" + new URLSearchParams({from, to}));
      if (s !== state || n !== s.request) return;
      s.view = "compare"; s.pair = {from, to, data}; s.message = "";
      draw(); viewport.scrollTop = 0; focus(body.querySelector(".rd-detail h3"));
    } catch (err) {
      if (s === state && n === s.request) { draw(); announce(err.message); }
    }
  }
  function renderCompare(box) {
    const {from, to, data} = s.pair;
    box.append(button("Back to revision " + s.rev.ordinal, () => {
      s.request++; s.view = "revision"; draw(); viewport.scrollTop = s.scrolls.revision || 0;
      focus(body.querySelector(".rd-detail h3"));
    }, "rd-text"), el("small", data.source === "docx" ? "Word document changes" :
      editableMarkdown() ? "Markdown changes" : "Extracted text changes", "rd-eyebrow"),
      heading("Revision " + ord(from) + " → Revision " + ord(to)));
    for (const warning of data.warnings || []) box.append(el("p", warning, "rd-warning"));
    if (s.citation) box.append(citationQuote());
    if (s.latest?.status === "missing")
      box.append(el("p", "Quote not found in revision " + ord(s.latest.head) + ". Your citation opens revision " + s.citation.ordinal + ".", "rd-warning"));
    for (const [type, id] of [["removed", from], ["added", to]]) {
      const before = s.revisions.find(r => r.id === from)?.title, after = s.revisions.find(r => r.id === to)?.title;
      if (before && after && before !== after) box.append(change(type, "Title · " + (type === "added" ? after : before), ord(id)));
    }
    if (data.status === "unavailable") {
      const failed = data.extraction_status === "failed";
      box.append(el("p", "Revision " + ord(data.revision) + (failed ? " has a failed extraction." : " is still indexing.")),
        link("Download saved original · R" + ord(data.revision), revURL(s.context.id, data.revision) + "/original"));
      box.append(failed ? button("Retry indexing", () => retryIndex(data.revision)) :
        button("Check again", () => compare(from, to)));
    } else {
      const changed = data.hunks.some(h => h.type !== "equal");
      if (!changed) {
        let message = s.context.kind === "source" ? "The extracted text is identical in these revisions." :
          "The Markdown text is identical in these revisions.";
        if (isWord() && data.bytes_changed) message = "The DOCX files differ. Their extracted text is identical.";
        box.append(el("p", message, "rd-meta"));
      }
      const diff = group("rd-diff");
      for (const h of data.hunks) {
        if (h.type !== "equal") diff.append(change(h.type, h.text, ord(h.type === "added" ? to : from)));
        else if (h.text.length > 480) {
          const chars = Array.from(h.text), details = el("details", null, "rd-context");
          details.append(el("summary", "Expand unchanged context"), el("p", chars.slice(180, -180).join("")));
          diff.append(el("p", chars.slice(0, 180).join(""), "rd-context"), details,
            el("p", chars.slice(-180).join(""), "rd-context"));
        } else diff.append(el("p", h.text, "rd-context"));
      }
      if (diff.childElementCount) box.append(diff);
    }
    box.append(group("rd-actions", button("Change revisions", choosePair),
      s.citation && button("Open cited passage · R" + s.citation.ordinal, () => chooseRevision(s.citation.revision))));
  }
  function change(type, text, ordinal) {
    const label = type === "added" ? "+ Added" : "− Removed";
    return group("rd-change rd-" + type, group("rd-change-label", el("strong", label),
      el("small", "Revision " + ordinal)), el("p", text));
  }
  async function findLatest() {
    const state = s, n = ++s.request;
    announce("Looking for the saved wording in the latest revision…");
    try {
      const result = await api(citeAPI(s.citation.citation) + "/latest");
      const [revs, head] = await Promise.all([
        api(docURL(state.context.id) + "/revisions"),
        api(revURL(state.context.id, result.head) + "?view=meta")
      ]);
      if (s !== state || n !== s.request) return;
      s.revisions = revs; s.context.head = result.head;
      s.latest = {...result, extraction: head.index_status || head.extraction_status}; s.message = "";
      draw(); focus(byId("rdLatest"));
    } catch (err) { if (s === state && n === s.request) announce(err.message); }
  }
  function renderLatest(box) {
    const l = s.latest, number = ord(l.head);
    const messages = {
      unique: "Wording found in revision " + number,
      ambiguous: l.matches.length + " possible matches in revision " + number,
      missing: "Quote not found in revision " + number,
      unavailable: "Revision " + number + (l.extraction === "failed" ? " has a failed extraction" : " is still indexing")
    };
    const result = group("rd-match", heading(messages[l.status], 4));
    result.id = "rdLatest"; result.tabIndex = -1;
    if (l.status === "missing") {
      result.classList.add("rd-warning");
      result.append(button("Compare revisions", () => compare(s.citation.revision, l.head)));
    } else if (l.status === "unavailable") {
      result.append(l.extraction === "failed" ? button("Retry indexing", () => retryIndex(l.head)) : button("Check again", findLatest));
    } else for (const [i, segments] of l.matches.entries()) {
      result.append(el("p", segments.map(seg => seg.context).join(" … ")),
        el("small", segments.map(seg => [seg.chunk_id, locationLabel(seg.location)].filter(Boolean).join(" · ")).join(" → ")),
        button(l.status === "unique" ? "Open match" : "Open match " + (i + 1), () => openMatch(segments)));
    }
    box.append(result);
  }
  async function openMatch(segments) {
    const state = s, n = ++s.request; announce("Opening matched passage…");
    try {
      const url = H + "/evidence/" + enc(segments[0].evidence_ref);
      const evidence = await getWindow(url);
      const rev = await api(revURL(state.context.id, evidence.revision) + "?view=meta");
      if (s !== state || n !== s.request) return;
      s.rev = windowedRevision(rev, url, evidence); s.segments = segments;
      s.refs = segments.map(seg => seg.evidence_ref); s.latest = null; s.message = "";
      draw(); scrollMatch();
    } catch (err) { if (s === state && n === s.request) announce(err.message); }
  }
  function draft(opts, base) {
    const title = opts.title || "", text = opts.markdown || "", folder = (opts.folder || []).join("/"), tags = (opts.tags || []).join(", ");
    return {title, markdown: text, base, initialTitle: title, initialMarkdown: text,
      initialFolder: folder, folderText: folder, initialTags: tags, tagsText: tags, start: text.length, end: text.length};
  }
  async function openWorkingCopy(revision) {
    const state = s;
    let current;
    if (isWord()) {
      const {openWordEditor} = await import("/static/word-editor.js");
      const word = await openWordEditor(state.path, {
        changed: () => { if (s === state) announce("Unsaved changes"); },
        ready: () => { if (s === state && !s.message) announce("Ready to edit."); },
        error: msg => { if (s === state) announce(msg); },
        save: copy => { if (s === state && !s.busy && !s.panel) saveWord(copy); },
        cancel: () => { if (s === state) closeReader(); }
      }, revision?.id);
      if (s !== state) { word.dispose(); return; }
      state.word = word;
      current = word.current;
    } else current = await api(H + "/markdown/open", {path: state.path, revision: revision?.id});
    if (s !== state) return;
    state.context = {...current, state: "tracked"};
    state.draft = draft({...current, title: current.draft_title || current.title, folder: s.folder, tags: s.tags}, current.head);
    state.draft.restoredFrom = revision?.id;
    state.view = "editor"; state.preview = false; state.request++;
    state.message = revision ? "Revision " + revision.ordinal + " is open as a draft. Save to write it to disk." : "";
  }
  async function edit(revision) {
    const state = s;
    state.busy = true; draw();
    try {
      await openWorkingCopy(revision);
    } catch (err) {
      if (s === state) state.message = err.message;
    } finally {
      if (s === state) {
        state.busy = false; draw(); viewport.scrollTop = 0; focus(byId("rdMarkdown"));
      }
    }
  }
  function create(opts = {}, trigger, back) {
    if (s?.busy) return;
    function start() {
      const state = session(opts); state.view = "editor"; state.draft = draft(opts); state.back = back;
      show(state, trigger); focus(byId("rdTitle"));
    }
    if (!back && dialog.open && hasDraft()) confirmExit(start); else start();
  }
  function restoreCaret() {
    const area = byId("rdMarkdown");
    if (!area) return;
    focus(area); area.setSelectionRange(s.draft.start, s.draft.end);
  }
  function updateDraft(fieldName, value) {
    s.draft[fieldName] = value;
    delete s.operations.save;
    const note = byId("rdDraftStatus");
    if (note) note.textContent = draftStatus();
  }
  function draftStatus() {
    const d = s.draft;
    if (d.restoredFrom) return "Draft from revision " + ord(d.restoredFrom) + " · Unsaved changes";
    return (d.base ? "Editing revision " + (s.context?.ordinal || ord(d.base)) : "New Document") + " · " +
      (dirty() ? "Unsaved changes" : "Draft in this tab");
  }
  function renderWordEditor() {
    if (!s.word.frame.isConnected) viewport.append(s.word.frame);
    renderWordCollection();
    if (s.draft.restoredFrom) footer.append(el("span", draftStatus(), "rd-meta"));
    if (s.word.comparison) {
      wordActions.append(button("View changes", event => {
        const prior = s;
        load({path: prior.path, comparison: prior.word.comparison}, event.currentTarget, prior);
      }));
    }
    wordActions.append(button("Insert citation", insertPrompt),
      button("Save As…", () => saveWord(true)), button("Save", () => saveWord(false), "primary"));
  }
  function renderWordCollection() {
    const archive = window.archiveCollection;
    const state = s;
    const path = state.path;
    const collapsed = narrowEditor.matches ? !mobileCollectionOpen : archive?.sidebarCollapsed() === true;
    collectionPane.dataset.collapsed = String(collapsed);
    collectionToggle.setAttribute("aria-expanded", String(!collapsed));
    collectionToggle.querySelector("span").textContent = collapsed ? "Expand Collection" : "Collapse Collection";
    collectionTree.hidden = collapsed;
    if (collapsed || collectionTree.dataset.path === path && collectionTree.childElementCount) return;
    collectionTree.dataset.path = path;
    collectionTree.replaceChildren(el("p", "Loading files…"));
    api("/api/collection").then(data => {
      if (s?.path !== path || collectionTree.dataset.path !== path || !s?.word) return;
      const root = {folders: new Map(), items: []};
      function folder(parts) {
        let node = root;
        for (const part of parts) {
          if (!node.folders.has(part)) node.folders.set(part, {folders: new Map(), items: []});
          node = node.folders.get(part);
        }
        return node;
      }
      for (const parts of data.folders) folder(parts);
      for (const item of data.items) if (!item.trashed) folder(item.folder).items.push(item);
      const activeFolder = data.items.find(item => item.path === path)?.folder || [];
      function branch(node, parts) {
        const rows = document.createDocumentFragment();
        const folders = [...node.folders.keys()].sort((a, b) => a.localeCompare(b));
        for (const name of folders) {
          const child = [...parts, name];
          const entry = el("details");
          const summary = el("summary", name);
          entry.open = archive?.editorFolderOpen(child) ??
            child.every((part, index) => part === activeFolder[index]);
          summary.onclick = () => archive?.setEditorFolderOpen(child, !entry.open);
          entry.append(summary, branch(node.folders.get(name), child));
          rows.append(entry);
        }
        for (const item of node.items.sort((a, b) => a.title.localeCompare(b.title))) {
          const row = button(item.filename || item.title,
            event => { if (item.path !== s.path) open(item, event.currentTarget); });
          if (item.path === path) row.setAttribute("aria-current", "true");
          rows.append(row);
        }
        return rows;
      }
      collectionTree.replaceChildren(branch(root, []));
    }).catch(() => {
      if (s?.path !== path) return;
      collectionTree.replaceChildren(button("Retry loading files", () => {
        collectionTree.replaceChildren();
        renderWordCollection();
      }));
    });
  }
  collectionToggle.onclick = () => {
    if (narrowEditor.matches) mobileCollectionOpen = !mobileCollectionOpen;
    else window.archiveCollection?.setSidebarCollapsed(!collectionTree.hidden);
    renderWordCollection();
  };
  narrowEditor.addEventListener("change", () => {
    mobileCollectionOpen = false;
    if (s?.word && !collectionPane.hidden) renderWordCollection();
  });
  function saveWord(asCopy) {
    const word = s.word;
    const previousHead = word.current.head;
    return write(asCopy ? "copyWord" : "saveWord", word.current.session, {generation: word.generation},
      asCopy ? "Choosing a new file…" : "Saving revision…", result => {
        if (result.cancelled) { announce("Save As cancelled."); return; }
        word.committed(result);
      if (asCopy) word.comparison = null;
      else if (!result.unchanged && previousHead !== result.head) {
        word.comparison = {from: previousHead, to: result.head};
      }
        s.path = result.index_path; s.panel = null; s.frozen = null;
        s.context = {...result, state: "tracked"};
        s.draft.restoredFrom = null; s.draft.base = result.head; s.draft.title = s.draft.initialTitle = result.title;
        s.message = (asCopy ? "Saved separate file. Revision " :
          result.unchanged ? "No content changes. Current revision " : "Saved revision ") + result.ordinal + ".";
        if (word.generation) s.message += " More changes are unsaved.";
        window.archiveCollection?.refresh(); draw();
      }, err => {
        if (!["file_changed", "stale_base"].includes(err.code)) return false;
        panel("File changed", box => box.append(el("p", err.message), button("Save As…", () => saveWord(true)),
          button("Reload from disk", () => confirmExit(() => load({path: s.path, edit: true}, opener, s.back)))));
        return true;
      }, op => word.submit(asCopy, op, s.draft.restoredFrom));
  }
  function renderEditor() {
    const d = s.draft;
    const title = el("input"); title.id = "rdTitle"; title.value = d.title;
    title.placeholder = "Untitled document"; title.maxLength = 200;
    title.oninput = () => updateDraft("title", title.value);
    title.readOnly = s.context?.kind === "source";
    const editor = group("rd-editor", field(title.readOnly ? "Filename" : "Page title", title));
    const format = button("Markdown", () => { s.preview = false; draw(); restoreCaret(); });
    const preview = button("Preview", () => { s.preview = true; draw(); focus(byId("rdPreview")); });
    format.setAttribute("aria-pressed", String(!s.preview)); preview.setAttribute("aria-pressed", String(!!s.preview));
    editor.append(group("rd-toolbar", group("rd-segment", format, preview), button("Insert citation", insertPrompt)));
    if (s.preview) {
      const previewBox = group("rd-prose rd-preview", d.markdown ? markdown(d.markdown) : el("p", "No content yet."));
      previewBox.id = "rdPreview"; previewBox.tabIndex = -1;
      editor.append(el("span", "Rendered preview", "rd-field"), previewBox);
    } else {
      const area = el("textarea"); area.id = "rdMarkdown"; area.value = d.markdown; area.spellcheck = true;
      area.placeholder = "Write your note in Markdown…";
      const caret = () => { d.start = area.selectionStart; d.end = area.selectionEnd; };
      for (const event of ["select", "keyup", "click", "blur"]) area.addEventListener(event, caret);
      area.oninput = () => { updateDraft("markdown", area.value); caret(); editorCitations(); };
      area.setSelectionRange(d.start, d.end);
      editor.append(field("Markdown source", area));
    }
    editor.append(el("p", "Save writes the current file. Save As creates a separate Markdown file.", "rd-meta"));
    const citations = el("div"); citations.id = "rdEditorCitations";
    let org = organization();
    if (!d.base) {
      const folder = el("input"); folder.value = d.folderText; folder.placeholder = "Collection root";
      folder.oninput = () => updateDraft("folderText", folder.value);
      const tagsField = el("input"); tagsField.value = d.tagsText;
      tagsField.oninput = () => updateDraft("tagsText", tagsField.value);
      org = group("rd-block", heading("Organization", 4), field("Collection folder", folder), field("Tags (comma-separated)", tagsField));
    }
    body.append(group("rd-two rd-write", editor, group("rd-details", citations, org)));
    const note = el("span", draftStatus(), "rd-meta"); note.id = "rdDraftStatus";
    footer.append(note, group("rd-actions", button("Cancel", closeReader), button("Save As…", saveAsPrompt), button("Save", save, "primary")));
    editorCitations();
    if (s.conflict) editor.append(button("Review newer revision", conflictPanel));
  }
  function editorCitations() {
    const box = byId("rdEditorCitations");
    if (!box) return;
    const refs = [...s.draft.markdown.matchAll(/\[[^\[\]\n]+\]\(([^()\n]+)\)/g)].map(match => citationId(match[1])).filter(Boolean);
    const key = JSON.stringify(refs);
    if (box.dataset.links === key) return;
    box.dataset.links = key; box.replaceChildren();
    if (!refs.length) return;
    const card = group("rd-block", heading("Citation sources", 4)); box.append(card);
    for (const id of new Set(refs)) {
      const entry = group("rd-citation-card", button("Open cited passage", () => followCitation(id)));
      card.append(entry);
      const state = s;
      state.citationData ||= new Map();
      let data = state.citationData.get(id);
      if (!data) {
        data = api(citeAPI(id) + "?view=meta"); state.citationData.set(id, data);
        data.catch(() => state.citationData.delete(id));
      }
      data.then(c => {
        if (entry.isConnected) entry.prepend(el("small", "Revision " + c.ordinal), el("blockquote", c.quote), el("p", c.title));
      }).catch(() => { if (entry.isConnected) entry.prepend(el("p", "Citation unavailable in this archive.")); });
    }
  }
  function insertPrompt() {
    const d = s.draft;
    panel("Insert citation", box => {
      const input = el("input"); input.placeholder = "/history/citations/…";
      box.append(field("Local citation link", input));
      if (lastPin) box.append(button("Use last pinned passage · Revision " + lastPin.ordinal, () => {
        input.value = citeURL(lastPin.id); focus(input);
      }));
      const insert = button("Insert at cursor", async () => {
        const id = citationId(input.value.trim());
        if (!id) { announce("Enter a citation link from this local archive."); focus(input); return; }
        const state = s, panelRef = s.panel;
        insert.disabled = true;
        try {
          const c = await api(citeAPI(id) + "?view=meta");
          if (s !== state || panelRef !== s.panel) return;
          const label = c.title.replace(/[\[\]\r\n]/g, " ") + " · Revision " + c.ordinal;
          if (s.word) {
            s.word.insertLink(location.origin + citeURL(c.citation), label);
            s.panel = null; s.message = "Citation inserted."; draw(); return;
          }
          const addition = "[" + label + "](" + citeURL(c.citation) + ")";
          updateDraft("markdown", d.markdown.slice(0, d.start) + addition + d.markdown.slice(d.end));
          d.start += addition.length; d.end = d.start;
          s.preview = false; s.panel = null; s.message = "Citation inserted."; draw(); restoreCaret();
        } catch (err) {
          if (s === state && panelRef === s.panel) { announce(err.message); insert.disabled = false; }
        }
      }, "primary");
      box.append(insert);
    });
  }
  function save() {
    const d = s.draft, title = d.title.trim();
    if (!title) { announce("Enter a page title before saving."); focus(byId("rdTitle")); return; }
    const payload = {title, markdown: d.markdown};
    if (s.context?.kind === "source") delete payload.title;
    if (d.restoredFrom) payload.restored_from = d.restoredFrom;
    if (d.base) payload.base = d.base;
    else {
      payload.folder = d.folderText.split("/").map(v => v.trim()).filter(Boolean);
      payload.tags = [...new Set(d.tagsText.split(",").map(v => v.trim()).filter(Boolean))];
    }
    return write("save", d.base ? docURL(s.context.id) + "/save" : H + "/pages", payload, "Saving revision…",
      result => {
        if (!d.base) { s.folder = payload.folder; s.tags = payload.tags; }
        return showCommit(result, (result.unchanged ? "No content changes. Current revision " : "Saved revision ") + result.ordinal + ".", s.context?.kind === "source");
      }, err => {
        if (err.code === "file_changed") {
          panel("File changed on disk", box => box.append(el("p", err.message),
            button("Save As…", saveAsPrompt), button("Reload from disk", () => confirmExit(() => load({path: s.path, edit: true}, opener, s.back)))));
          return true;
        }
        if (err.status !== 409 || err.code !== "stale_base") return false;
        s.conflict = err.current_head; s.message = "A newer revision was saved. Your draft is still in this tab.";
        conflictPanel(); return true;
      });
  }
  function saveAsPrompt() {
    const d = s.draft;
    const file = s.context?.disk_path || "";
    const stem = (file.split("/").pop() || d.title || "Untitled").replace(/\.md$/i, "").replaceAll("/", "-");
    const name = stem + (d.base ? " copy.md" : ".md");
    panel("Save As", box => {
      const input = el("input");
      input.value = file ? file.slice(0, file.lastIndexOf("/") + 1) + name : "";
      input.placeholder = "/path/to/" + name;
      const choose = button("Choose folder…", async () => {
        choose.disabled = true;
        try {
          const result = await api("/api/import/pick", {kind: "folder"});
          if (result.paths?.length) input.value = result.paths[0] + "/" + (input.value.split("/").pop() || name);
        } catch (err) { if (input.isConnected) announce(err.message); }
        finally { choose.disabled = false; focus(input); }
      });
      const submit = () => {
        if (!input.value.trim()) { announce("Enter a .md file path."); focus(input); return; }
        const payload = {path: input.value, markdown: d.markdown,
          folder: d.folderText.split("/").map(v => v.trim()).filter(Boolean),
          tags: [...new Set(d.tagsText.split(",").map(v => v.trim()).filter(Boolean))]};
        if (d.base && s.context) Object.assign(payload, {document: s.context.id, revision: d.restoredFrom || d.base});
        write("saveAs", H + "/markdown/save-as", payload, "Saving new file…",
          result => showCommit(result, "Saved separate file. Revision 1.", true));
      };
      input.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); submit(); } };
      box.append(field("New Markdown file path", input), group("rd-actions", choose,
        button("Cancel", dismiss), button("Save new file", submit, "primary")));
    });
  }
  function conflictPanel() {
    panel("A newer revision was saved", box => {
      box.append(el("p", "Compare your draft with the latest page or save it as a separate document."),
        group("rd-actions", button("Compare with latest", compareDraft), button("Save as new document", forkDraft, "primary"),
          button("Use latest", () => confirmExit(() => load({path: s.path, edit: true, folder: s.folder, tags: s.tags}, opener, s.back)))));
    });
  }
  function forkDraft() {
    if (s.context?.kind === "source") return saveAsPrompt();
    s.draft.base = null; s.draft.restoredFrom = null; s.conflict = null; s.panel = null; s.message = "";
    draw(); save();
  }
  async function compareDraft() {
    const state = s, panelRef = s.panel;
    announce("Loading latest revision…");
    try {
      const c = await api(H + "/context?" + new URLSearchParams({path: s.path}));
      const latest = await api(revURL(state.context.id, c.head));
      if (s !== state || panelRef !== s.panel) return;
      s.message = "";
      panel("Draft and latest revision", box => {
        const column = (label, title, text) => group("rd-draft-column", el("small", label), heading(title, 4),
          group("rd-prose", text ? markdown(text) : el("p", "Empty document.")));
        box.append(group("rd-draft-pair", column("Your draft", s.draft.title, s.draft.markdown),
          column("Latest · Revision " + latest.ordinal, latest.title, latest.markdown)),
          group("rd-actions", button("Keep editing", dismiss), button("Save as new document", forkDraft, "primary"),
            button("Use latest", () => confirmExit(() => load({path: s.path, edit: true}, opener, s.back)))));
      });
    } catch (err) { if (s === state && panelRef === s.panel) announce(err.message); }
  }
  dialog.addEventListener("keydown", e => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s" && s?.view === "editor" && !s.panel) {
      e.preventDefault(); if (s.word) saveWord(e.shiftKey); else if (e.shiftKey) saveAsPrompt(); else save();
    }
  });
  window.archiveReader = {open, create, markdown};
  const editorTab = document.referrer && new URL(document.referrer).origin === location.origin
    ? new URLSearchParams(location.search).get("editWord") : null;
  const bookmarked = citationId(location.href);
  if (editorTab) open({path: editorTab, edit: true});
  else if (bookmarked) open({citation: bookmarked});
})();
