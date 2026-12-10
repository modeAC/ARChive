(() => {
  const section = document.getElementById("collection");
  const tree = document.getElementById("collectionTree");
  const detail = document.getElementById("collectionDetail");
  const sidebarContent = document.getElementById("collectionSidebarContent");
  const sidebarToggle = document.getElementById("collectionSidebarToggle");
  const narrow = matchMedia("(max-width:600px)");
  const folderKey = parts => "folder:" + JSON.stringify(parts);
  const itemKey = id => "file:" + id;
  const rootKey = folderKey([]);
  const folderLabel = parts => ["Collection", ...parts].join(" / ");
  const countLabel = (n, noun) => n + " " + noun + (n === 1 ? "" : "s");
  const fileLabel = item => item.filename || (item.kind === "page" ? item.title + ".md" : item.title);
  const fileType = item => item.kind === "page" ? "MD" : (item.path.split(".").at(-1) || "").toUpperCase();
  const byTitle = (first, second) => first.title.localeCompare(second.title);
  let items = [], folders = [], itemsByKey = new Map(), itemsByPath = new Map(), folderChildren = new Map(), folderItems = new Map();
  let selection = rootKey, mode = "", expanded = new Set([rootKey]), treeScroll = 0, treeReturn = null;
  let generation = 0, previewGeneration = 0, operation, undo;
  let staged = [], destination = [], job = null, pollTimer, pollGeneration = 0, importing = false, picking = false;

  function preference(key) {
    try { return JSON.parse(localStorage.getItem("archive.collection." + key)); }
    catch { return null; }
  }
  function savePreference(key, value) {
    try { localStorage.setItem("archive.collection." + key, JSON.stringify(value)); }
    catch { /* Keep the current layout when storage is unavailable. */ }
  }
  const priorFolders = preference("expanded");
  if (Array.isArray(priorFolders)) expanded = new Set(priorFolders.filter(key => typeof key === "string"));
  const editorFolders = new Map(Object.entries(preference("editor-folders") || {}));
  let sidebarCollapsed = preference("sidebar");
  function setSidebarCollapsed(collapsed) {
    sidebarCollapsed = collapsed;
    savePreference("sidebar", collapsed);
    renderSidebar();
  }
  function renderSidebar() {
    const collapsed = sidebarCollapsed === true;
    sidebarContent.hidden = collapsed;
    sidebarToggle.closest("aside").dataset.collapsed = String(collapsed);
    sidebarToggle.setAttribute("aria-expanded", String(!collapsed));
    sidebarToggle.querySelector("span").textContent = collapsed ? "Expand Collection" : "Collapse Collection";
  }
  sidebarToggle.onclick = () => setSidebarCollapsed(!sidebarContent.hidden);
  renderSidebar();

  function el(tag, text, cls) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    if (cls) result.className = cls;
    return result;
  }
  function icon(name) {
    const ns = "http://www.w3.org/2000/svg";
    const drawing = document.createElementNS(ns, "svg");
    drawing.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(ns, "use");
    use.setAttribute("href", "#col-" + name);
    drawing.append(use);
    return drawing;
  }
  function button(label, action, cls, glyph) {
    const control = el("button", undefined, cls);
    control.type = "button";
    if (glyph) control.append(icon(glyph));
    control.append(label);
    control.onclick = action;
    return control;
  }
  function actions(...controls) {
    const group = el("div", undefined, "collection-actions");
    group.append(...controls);
    return group;
  }
  function notice(message = "", label, action) {
    $("collectionNotice").hidden = !message;
    $("collectionMessage").textContent = message;
    $("collectionNoticeActions").replaceChildren(...(label ? [button(label, action, "collection-link")] : []));
  }
  function buildIndex(data) {
    items = data.items;
    itemsByKey = new Map(items.map(item => [itemKey(item.id), item]));
    itemsByPath = new Map(items.map(item => [item.path, item]));
    const paths = new Map([[rootKey, []]]);
    for (const folder of [...data.folders, ...items.map(item => item.folder)]) {
      for (let i = 1; i <= folder.length; i++) {
        const prefix = folder.slice(0, i);
        paths.set(folderKey(prefix), prefix);
      }
    }
    folders = [...paths.values()].sort((a,b) => folderLabel(a).localeCompare(folderLabel(b)));
    folderChildren = new Map(folders.map(folder => [folderKey(folder), []]));
    folderItems = new Map(folders.map(folder => [folderKey(folder), []]));
    for (const parts of folders) {
      if (parts.length) folderChildren.get(folderKey(parts.slice(0,-1))).push(parts);
    }
    for (const item of items.filter(i => !i.trashed).sort(byTitle)) folderItems.get(folderKey(item.folder)).push(item);
  }
  function folderOf(key = selection) {
    if (key.startsWith("folder:")) return JSON.parse(key.slice(7));
    return itemsByKey.get(key)?.folder || [];
  }
  function expandPath(folder) {
    for (let i = 0; i <= folder.length; i++) expanded.add(folderKey(folder.slice(0,i)));
  }
  function treeElement(key) { return tree.querySelector('[data-key="' + CSS.escape(key) + '"]'); }
  function selectedTreeRow() {
    const visible = treeElement(selection);
    if (visible) return visible;
    const folder = folderOf();
    for (let depth = folder.length; depth >= 0; depth--) {
      const row = treeElement(folderKey(folder.slice(0, depth)));
      if (row) return row;
    }
  }
  function currentTreeControl() {
    if (sidebarContent.hidden) return sidebarToggle;
    if (mode === "trash") return $("collectionTrash");
    if (mode === "pages") return $("collectionPages");
    return selectedTreeRow();
  }
  function indicateSelection() {
    const auxiliary = mode === "trash" || mode === "pages";
    const focusable = selectedTreeRow();
    $("collectionTrash").setAttribute("aria-current", String(mode === "trash"));
    $("collectionPages").setAttribute("aria-current", String(mode === "pages"));
    for (const row of tree.querySelectorAll("[role=treeitem]")) {
      const selected = row.dataset.key === selection;
      row.setAttribute("aria-selected", String(!auxiliary && selected));
      row.tabIndex = row === focusable ? 0 : -1;
    }
  }
  function renderTree() {
    const prior = document.activeElement.closest("#collectionTree [role=treeitem]")?.dataset.key;
    function branch(key, label, depth, isFolder) {
      const entry = el("div"), line = el("div", undefined, "collection-row");
      entry.setAttribute("role", "treeitem");
      entry.setAttribute("aria-label", label);
      entry.setAttribute("aria-level", depth + 1);
      entry.dataset.key = key;
      line.style.setProperty("--depth", String(depth));
      const disclosure = el("span", undefined, "collection-disclosure");
      if (isFolder) {
        entry.setAttribute("aria-expanded", String(expanded.has(key)));
        disclosure.dataset.toggle = "true";
        disclosure.append(icon("chevron"));
      } else {
        line.draggable = true;
      }
      line.append(disclosure, icon(isFolder ? "folder" : "file"), el("span", label));
      entry.append(line);
      if (isFolder && expanded.has(key)) {
        const children = el("div");
        children.setAttribute("role", "group");
        for (const folder of folderChildren.get(key) || []) children.append(branch(folderKey(folder), folder.at(-1), depth+1, true));
        for (const item of folderItems.get(key) || []) children.append(branch(itemKey(item.id), fileLabel(item), depth+1, false));
        if (children.childElementCount) entry.append(children);
      }
      return entry;
    }
    tree.replaceChildren(branch(rootKey, "All files", 0, true));
    indicateSelection();
    if (prior) (treeElement(prior) || currentTreeControl())?.focus({preventScroll:true});
  }
  function mobilePanel(show, opener) {
    if (show && section.dataset.detail !== "true") {
      treeScroll = window.scrollY;
      treeReturn = opener || currentTreeControl();
    }
    section.dataset.detail = String(show);
  }
  function focusHeading() {
    const heading = detail.querySelector("h2");
    if (heading && !section.hidden) heading.focus({preventScroll: !narrow.matches});
  }
  function select(key, {panel = true, focus = true, opener} = {}) {
    const row = itemsByKey.get(key);
    if (row?.trashed) return;
    const ancestor = row ? row.folder : folderOf(key).slice(0,-1);
    const needExpansion = !expanded.has(folderKey(ancestor));
    expandPath(ancestor);
    selection = key;
    mode = "";
    notice();
    if (needExpansion || !treeElement(key)) renderTree();
    else indicateSelection();
    if (panel) {
      mobilePanel(true, opener || treeElement(key));
      treeReturn = treeElement(key);
    }
    renderDetail();
    if (focus) {
      if (panel && narrow.matches) focusHeading();
      else currentTreeControl()?.focus({preventScroll: true});
    }
  }
  function view(next, opener) {
    mobilePanel(true, opener);
    mode = next;
    notice();
    indicateSelection();
    renderDetail();
    focusHeading();
  }
  function back() {
    mode = "";
    notice();
    mobilePanel(false);
    indicateSelection();
    renderDetail();
    const target = treeReturn?.isConnected && !treeReturn.closest(".collection-detail") ? treeReturn : currentTreeControl();
    target?.focus({preventScroll:true});
    window.scrollTo(0, treeScroll);
  }
  $("collectionBack").onclick = back;
  function toggle(key) {
    if (expanded.has(key)) expanded.delete(key);
    else expanded.add(key);
    savePreference("expanded", [...expanded]);
    renderTree();
    treeElement(key)?.focus({preventScroll:true});
  }
  tree.onclick = e => {
    const row = e.target.closest("[role=treeitem]");
    if (!row) return;
    if (e.target.closest("[data-toggle]")) { toggle(row.dataset.key); return; }
    select(row.dataset.key, {opener: row});
  };
  tree.ondblclick = e => {
    if (e.target.closest("[data-toggle]")) return;
    const row = e.target.closest("[role=treeitem]");
    if (!row) return;
    const item = itemsByKey.get(row.dataset.key);
    if (item) openItem(item, row);
    else toggle(row.dataset.key);
  };
  tree.onkeydown = e => {
    const row = e.target.closest("[role=treeitem]");
    if (!row || e.altKey || e.metaKey || e.ctrlKey) return;
    const key = row.dataset.key, rows = [...tree.querySelectorAll("[role=treeitem]")];
    const index = rows.indexOf(row), isFolder = key.startsWith("folder:");
    let next;
    switch (e.key) {
      case "ArrowDown": next = rows[Math.min(index+1, rows.length-1)]; break;
      case "ArrowUp": next = rows[Math.max(0,index-1)]; break;
      case "Home": next = rows[0]; break;
      case "End": next = rows.at(-1); break;
      case "ArrowRight":
        if (isFolder && !expanded.has(key)) toggle(key);
        else if (isFolder) next = row.querySelector("[role=group]>[role=treeitem]");
        break;
      case "ArrowLeft":
        if (isFolder && expanded.has(key)) toggle(key);
        else next = row.parentElement.closest("[role=treeitem]");
        break;
      case "Enter":
        if (isFolder) {
          if (narrow.matches) select(key, {opener:row});
          else toggle(key);
        } else openItem(itemsByKey.get(key), row);
        break;
      case " ":
        select(key, {opener: row});
        break;
      case "Backspace": case "Delete":
        if (!isFolder) { selection = key; view("delete", row); }
        break;
      default: return;
    }
    e.preventDefault();
    if (next) {
      select(next.dataset.key, {panel:false, focus:false});
      next.focus();
    }
  };
  const dragType = "application/x-archive-item";
  let dragged = null;
  tree.ondragstart = e => {
    const key = e.target.closest("[role=treeitem]")?.dataset.key;
    dragged = itemsByKey.get(key);
    if (!dragged) return;
    e.dataTransfer.setData(dragType, dragged.id);
    e.dataTransfer.effectAllowed = "move";
  };
  function dropFolder(e) {
    const line = e.target.closest(".collection-row");
    if (line?.parentElement.dataset.key.startsWith("folder:") && dragged && e.dataTransfer.types.includes(dragType)) return line;
  }
  tree.ondragover = e => {
    const line = dropFolder(e);
    if (line && line.parentElement.dataset.key !== folderKey(dragged.folder)) {
      e.preventDefault();
      line.classList.add("drop-here");
      e.dataTransfer.dropEffect = "move";
    }
  };
  tree.ondragleave = e => {
    const line = e.target.closest(".drop-here");
    if (line && !line.contains(e.relatedTarget)) line.classList.remove("drop-here");
  };
  tree.ondragend = () => {
    dragged = null;
    for (const line of tree.querySelectorAll(".drop-here")) line.classList.remove("drop-here");
  };
  tree.ondrop = e => {
    const line = dropFolder(e);
    if (!line || e.dataTransfer.getData(dragType) !== dragged.id) return;
    e.preventDefault();
    line.classList.remove("drop-here");
    move(dragged, folderOf(line.parentElement.dataset.key));
    dragged = null;
  };

  function detailHeader(title, crumb, subtitle) {
    const path = el("div", undefined, "collection-path");
    path.append(icon("folder"), el("span", crumb));
    const heading = el("h2", title);
    heading.tabIndex = -1;
    detail.replaceChildren(path, heading);
    if (subtitle) detail.append(el("p", subtitle, "collection-meta"));
    return heading;
  }
  function listRow(label, sub, action, glyph, trailing) {
    const row = el("div", undefined, "collection-list-row");
    const content = el("span", label);
    if (sub) content.append(el("small", sub));
    const main = action ? button("", action, "collection-record", glyph) : el("div", undefined, "collection-label");
    if (!action && glyph) main.append(icon(glyph));
    main.append(content);
    row.append(main);
    if (trailing) row.append(trailing);
    return row;
  }
  function openItem(item, opener, edit = false) {
    window.archiveReader.open({...item, edit}, opener);
  }
  function renderFolder() {
    const folder = folderOf(), children = folderChildren.get(selection) || [], files = folderItems.get(selection) || [];
    detailHeader(folder.at(-1) || "All files", folderLabel(folder.slice(0,-1)), countLabel(children.length, "folder") + " · " + countLabel(files.length, "file"));
    const list = el("div", undefined, "collection-list");
    for (const child of children) list.append(listRow(child.at(-1), null, () => select(folderKey(child)), "folder", icon("chevron")));
    for (const item of files) list.append(listRow(fileLabel(item), item.kind === "page" ? "Markdown document" : "Imported source",
      () => select(itemKey(item.id)), "file", el("span", fileType(item), "collection-ext")));
    if (!files.length && !children.length) list.append(el("p","This folder is empty.","collection-empty"));
    detail.append(list, button("New folder", e => view("folder",e.currentTarget), "collection-link", "plus"));
  }
  function renderPages() {
    const pages = items.filter(i => i.kind === "page" && !i.trashed).sort(byTitle);
    detailHeader("Pages", "Collection", countLabel(pages.length, "authored document"));
    const list = el("div", undefined, "collection-list");
    for (const item of pages) {
      const subtitle = [folderLabel(item.folder), item.ordinal && "Revision " + item.ordinal].filter(Boolean).join(" · ");
      const row = listRow(item.title, subtitle, e => openItem(item,e.currentTarget), "file", el("span","MD","collection-ext"));
      row.querySelector("button").dataset.path = item.path;
      list.append(row);
    }
    if (!pages.length) list.append(el("p","Choose New Document to write your first Markdown page.","collection-empty"));
    detail.append(list);
  }
  function renderTrash() {
    const trash = items.filter(i => i.trashed).sort(byTitle);
    detailHeader("Trash","Collection / Trash",trash.length ? "Restore a file to its previous folder." : "Trash is empty.");
    const list = el("div", undefined, "collection-list");
    for (const item of trash) list.append(listRow(fileLabel(item), folderLabel(item.folder), null, "file",
      button("Restore", () => restore(item), undefined, "back")));
    detail.append(list);
  }
  async function preview(item, panel, token) {
    try {
      let text, emptyMessage = "No extracted text is available.";
      const markdown = item.kind === "page";
      if (markdown || (item.document_id && item.head)) {
        let doc = item.document_id, head = item.head;
        if (!doc || !head) {
          const context = await api("/api/history/context?" + new URLSearchParams({path:item.path}));
          doc = context.document_id || context.id;
          head = context.head;
        }
        const revision = await api("/api/history/documents/" + encodeURIComponent(doc) + "/revisions/" + encodeURIComponent(head));
        if (markdown) {
          text = revision.markdown;
          emptyMessage = "This document is empty.";
        } else {
          text = revision.passages.slice(0,3).map(row => row.text).join("\n\n");
          if (["running","pending"].includes(revision.extraction_status)) emptyMessage = "The saved revision is still indexing.";
          else if (revision.extraction_status === "failed") emptyMessage = "Extraction failed. Open the file to download its saved original or retry indexing.";
        }
      } else {
        const doc = await api("/api/document?" + new URLSearchParams({path:item.path}));
        text = doc.rows.slice(0,3).map(row => row.text).join("\n\n");
      }
      if (token !== previewGeneration) return;
      if (!text) panel.textContent = emptyMessage;
      else {
        const excerpt = [...text].slice(0,1800).join("");
        const display = excerpt.length < text.length ? excerpt.trimEnd() + "…" : excerpt;
        panel.replaceChildren(markdown ? window.archiveReader.markdown(display) : document.createTextNode(display));
      }
    } catch (e) {
      if (token !== previewGeneration) return;
      panel.replaceChildren(el("p", e.message), button("Retry preview", () => preview(item,panel,token), "collection-link"));
    }
  }
  function renderItem(item) {
    const heading = detailHeader(item.title, folderLabel(item.folder));
    const type = el("div",undefined,"collection-type");
    type.append(el("span",fileType(item),"collection-format"), item.kind === "page" ? "Markdown document" : "Imported source");
    heading.before(type);
    if (item.ordinal) {
      const index = item.index_status && item.index_status !== "complete" ? " · Indexing " + item.index_status : "";
      detail.append(el("p","Revision " + item.ordinal + index,"collection-meta"));
    }
    if (item.kind === "source") detail.append(el("p",item.path,"collection-meta"));
    const editOrNote = item.kind === "page" || /\.(md|docx)$/i.test(item.path)
      ? button(fileType(item) === "DOCX" ? "Edit DOCX" : "Edit Markdown", e => openItem(item, e.currentTarget, true), undefined,"edit")
      : button("Create note", e => window.archiveReader.create({folder:item.folder, tags:[], title:item.title + " note"}, e.currentTarget), undefined,"plus");
    detail.append(actions(button("Open", e => openItem(item,e.currentTarget), "primary","open"), editOrNote,
      button("Move…", e => view("move",e.currentTarget), undefined,"move"),
      button("Delete…", e => view("delete",e.currentTarget),"collection-delete","trash")));
    const subhead = el("div", undefined, "collection-subhead"), tags = el("div", undefined,"collection-tags");
    for (const tag of item.tags) tags.append(el("span",tag,"collection-tag"));
    tags.append(button("Edit tags", e => view("tags",e.currentTarget),"collection-link"));
    subhead.append(el("h3","Preview"), tags);
    const panel = el("div","Loading preview…","collection-preview");
    detail.append(subhead,panel);
    preview(item, panel, previewGeneration);
  }
  function cancelDetail() {
    mode = "";
    renderDetail();
    focusHeading();
    notice();
  }
  function fieldsForm(label, current, buttonLabel, submit, multi = false) {
    const form = el("form", undefined, "collection-form");
    const input = el("input"), fieldLabel = el("label", label);
    input.id = "collectionValue";
    input.value = current;
    input.required = !multi;
    fieldLabel.htmlFor = input.id;
    const commit = button(buttonLabel, null, "primary");
    commit.type = "submit";
    form.append(fieldLabel, input);
    if (multi) form.append(el("p","Separate tags with commas.","collection-help"));
    form.append(actions(button("Cancel",cancelDetail),commit));
    form.onsubmit = event => {
      event.preventDefault();
      submit(input.value);
    };
    return form;
  }
  function renderOperation(item) {
    if (mode === "folder") {
      const parent = folderOf();
      detailHeader("New folder",folderLabel(parent));
      detail.append(fieldsForm("Folder name","","Create folder",raw => {
        const name = raw.trim();
        if (!name || /[/\\]/.test(name) || name === "." || name === "..") {
          notice("Enter a folder name without path separators.");
          return;
        }
        const folder = [...parent,name];
        write("/api/collection/folders", {folder}, async () => {
          if (!(await refresh())) return;
          select(folderKey(folder));
          notice("Created " + folderLabel(folder) + ".");
        });
      }));
      return;
    }
    if (mode === "tags") {
      detailHeader("Edit tags", folderLabel(item.folder), fileLabel(item));
      detail.append(fieldsForm("Tags", item.tags.join(", "), "Save tags", value => {
        const tags = [...new Set(value.split(",").map(tag => tag.trim()).filter(Boolean))];
        change(item, {tags}, () => { select(itemKey(item.id)); notice("Tags saved."); });
      }, true));
    } else if (mode === "move") {
      detailHeader("Move to folder", folderLabel(item.folder), fileLabel(item));
      const form = el("form",undefined,"collection-form");
      const choices = el("div",undefined,"collection-choices");
      choices.setAttribute("role","radiogroup");
      choices.setAttribute("aria-label","Destination folder");
      const commit = button("Move here",null,"primary");
      commit.type = "submit";
      commit.disabled = true;
      for (const folder of folders) {
        const label = el("label",undefined,"collection-choice"), radio = el("input");
        radio.type = "radio";
        radio.name = "collectionDestination";
        radio.value = JSON.stringify(folder);
        radio.disabled = radio.value === JSON.stringify(item.folder);
        label.append(radio,icon("folder"),el("span",folderLabel(folder)));
        if (radio.disabled) label.append(el("small","Current folder"));
        choices.append(label);
      }
      choices.onchange = () => { commit.disabled = false; };
      form.onsubmit = e => {
        e.preventDefault();
        if (form.elements.collectionDestination.value) move(item,JSON.parse(form.elements.collectionDestination.value));
      };
      form.append(choices,actions(button("Cancel",cancelDetail),commit));
      detail.append(form);
    } else {
      detailHeader("Move file to Trash?",folderLabel(item.folder),fileLabel(item));
      detail.append(el("p",item.kind === "page" ? "You can restore this document and its revisions from Trash." :
        "The original file stays on disk. Saved citations remain available.", "collection-meta"),
        actions(button("Cancel",cancelDetail),button("Move to Trash", () => trashItem(item),"collection-destructive","trash")));
    }
  }
  function renderDetail() {
    previewGeneration++;
    const item = itemsByKey.get(selection);
    if (mode === "pages") renderPages();
    else if (mode === "trash") renderTrash();
    else if (mode === "import") renderImport();
    else if (mode === "results") renderResults();
    else if (mode === "folder" || (item && ["tags","move","delete"].includes(mode))) renderOperation(item);
    else if (item && !item.trashed) renderItem(item);
    else renderFolder();
  }
  async function refresh({redraw = true} = {}) {
    const request = ++generation;
    try {
      const data = await api("/api/collection");
      if (request !== generation) return;
      const focused = document.activeElement;
      buildIndex(data);
      const selected = itemsByKey.get(selection);
      if (!folderChildren.has(selection) && (!selected || selected.trashed)) {
        selection = rootKey;
        if (["move","tags","delete"].includes(mode)) mode = "";
      }
      $("collectionCount").textContent = countLabel(items.filter(i=>!i.trashed).length,"file") + " · " + countLabel(folders.length-1,"folder");
      $("collectionTrashCount").textContent = items.filter(i=>i.trashed).length;
      renderTree();
      if (redraw && !["folder","move","tags","delete","import"].includes(mode)) {
        const returnLabel = detail.contains(focused) && focused.tagName === "BUTTON" ? focused.textContent : null;
        renderDetail();
        if (returnLabel) [...detail.querySelectorAll("button")].find(b => b.textContent === returnLabel)?.focus({preventScroll:true});
      }
      return true;
    } catch (e) {
      if (request === generation) notice(e.message, "Retry loading", () => refresh());
      return false;
    }
  }
  function activeOperation(busy) {
    section.setAttribute("aria-busy", String(busy));
    detail.inert = busy;
    tree.inert = busy;
    for (const control of [$("collectionNew"), $("collectionImport"), $("collectionTrash"), $("collectionPages")]) control.disabled = busy;
  }
  async function write(url, fields, done) {
    if (operation?.busy) return;
    const signature = JSON.stringify([url,fields]);
    if (operation?.signature !== signature) operation = {signature, id:crypto.randomUUID()};
    const pending = operation;
    pending.busy = true;
    activeOperation(true);
    notice("Saving…");
    let result;
    try {
      result = await api(url, {...fields,operation_id:pending.id});
    } catch (e) {
      pending.busy = false;
      activeOperation(false);
      if (e.status === 409) {
        operation = null;
        undo = null;
        mode = "";
        await refresh();
        notice(e.message + " Review the latest collection details before trying again.");
        focusHeading();
      } else {
        notice(e.message,"Retry",() => write(url,fields,done));
      }
      return;
    }
    operation = null;
    activeOperation(false);
    await done(result);
  }
  function change(item, fields, done) {
    return write("/api/collection/items/" + encodeURIComponent(item.id), {base:item.version, ...fields}, async result => {
      // The write receipt also identifies the version to which Undo may safely apply.
      const updated = result.item || result;
      if (!(await refresh({redraw:false}))) return;
      done(updated);
    });
  }
  function undoNotice(message, item, version, reverse, after) {
    undo = {item, version, reverse, after};
    notice(message, "Undo", async () => {
      const record = undo;
      if (!record || operation?.busy) return;
      const key = itemKey(record.item.id);
      if (!(await refresh({redraw:false}))) return;
      const current = itemsByKey.get(key);
      if (!current || current.version !== record.version) {
        undo = null;
        renderDetail();
        notice("This file changed again. Review its current location before moving it.");
        return;
      }
      change(current, record.reverse, () => {
        undo = null;
        select(key);
        notice(record.after);
      });
    });
  }
  function move(item, folder) {
    if (!item || item.trashed || folderKey(folder) === folderKey(item.folder)) return;
    change(item, {folder}, result => {
      select(itemKey(item.id));
      undoNotice("Moved to " + folderLabel(folder) + ".",item,result.version,{folder:item.folder},"Move undone.");
    });
  }
  function trashItem(item) {
    change(item, {trashed:true}, result => {
      select(folderKey(item.folder));
      undoNotice(fileLabel(item) + " moved to Trash.",item,result.version,{trashed:false},"Restored to " + folderLabel(item.folder) + ".");
    });
  }
  function restore(item) {
    change(item, {trashed:false}, () => {
      select(itemKey(item.id));
      notice("Restored to " + folderLabel(item.folder) + ".");
    });
  }
  $("collectionNew").onclick = e => window.archiveReader.create({folder:folderOf(), tags:[]}, e.currentTarget);
  $("collectionPages").onclick = e => view("pages",e.currentTarget);
  $("collectionTrash").onclick = e => view("trash",e.currentTarget);

  function hasJob() { return job && (job.running || job.error || job.files?.length || job.id); }
  function openImport(opener) {
    if (job?.running) { view("results",opener); return; }
    if (!staged.length) destination = folderOf();
    view("import",opener);
  }
  $("collectionImport").onclick = e => openImport(e.currentTarget);
  function stage(paths) {
    for (const path of paths) if (typeof path === "string" && path && !staged.includes(path)) staged.push(path);
    if (mode === "import") renderDetail();
  }
  async function pick(kind) {
    if (picking) return;
    picking = true;
    const opener = document.activeElement;
    const dataMode = mode;
    for (const b of detail.querySelectorAll(".collection-picker button")) b.disabled = true;
    notice("Waiting for your selection…");
    try {
      const result = await api("/api/import/pick",{kind});
      if (result.cancelled) notice("Selection cancelled.");
      else if (!result.paths?.length) notice("No paths selected.");
      else { stage(result.paths); notice(countLabel(result.paths.length,"path") + " selected."); }
    } catch (e) {
      notice(e.message + " You can enter a local path below.");
      const typed = detail.querySelector(".collection-path-form");
      if (typed) typed.open = true;
    } finally {
      picking = false;
      for (const b of detail.querySelectorAll(".collection-picker button")) b.disabled = false;
      if (mode === dataMode && !opener.isConnected) detail.querySelector('[data-pick="' + kind + '"]')?.focus({preventScroll:true});
    }
  }
  function renderImport() {
    detailHeader("Import files",folderLabel(destination),"Add existing files to this Collection. Their originals stay on disk.");
    const form = el("div",undefined,"collection-form");
    const label = el("label","Destination folder"), selectFolder = el("select");
    selectFolder.id = "importDestination";
    label.htmlFor = selectFolder.id;
    for (const folder of folders) {
      const option = el("option",folderLabel(folder));
      option.value = JSON.stringify(folder);
      selectFolder.append(option);
    }
    selectFolder.value = JSON.stringify(destination);
    selectFolder.onchange = () => {
      destination = JSON.parse(selectFolder.value);
      detail.querySelector(".collection-path span").textContent = folderLabel(destination);
    };
    form.append(label,selectFolder);
    const picker = el("div",undefined,"collection-picker");
    const files = button("Choose files", () => pick("files")), folder = button("Choose folder", () => pick("folder"));
    files.dataset.pick = "files";
    folder.dataset.pick = "folder";
    files.disabled = folder.disabled = picking;
    picker.append(icon("upload"),el("strong","Choose files or a folder"),
      el("p","PDF, DOCX, Markdown and plain text. Folders include subfolders.","collection-help"),actions(files,folder));
    const typed = el("details",undefined,"collection-path-form"), pathForm = el("form");
    const pathLabel = el("label","File or folder path on this Mac"), input = el("input"), add = button("Add path",null);
    input.id = "importPath";
    pathLabel.htmlFor = input.id;
    input.placeholder = "~/Documents/Archive";
    input.required = true;
    add.type = "submit";
    const pathControls = el("div",undefined,"collection-path-input");
    pathControls.append(input,add);
    pathForm.append(pathLabel,pathControls);
    pathForm.onsubmit = e => {
      e.preventDefault();
      if (!input.value.trim()) return;
      stage([input.value.trim()]);
      detail.querySelector(".collection-path-form").open = true;
      $("importPath").focus({preventScroll:true});
    };
    typed.append(el("summary","Enter a local path"),pathForm);
    form.append(picker,typed);
    if (staged.length) {
      const list = el("div",undefined,"collection-list");
      for (const path of staged) {
        const remove = button("Remove", () => {
          staged = staged.filter(p => p !== path);
          renderDetail();
          detail.querySelector(".collection-list-row button, .collection-picker button")?.focus({preventScroll:true});
        },"collection-link");
        remove.setAttribute("aria-label","Remove " + path);
        list.append(listRow(path,"Queued",null,null,remove));
      }
      form.append(list);
    }
    if (hasJob()) form.append(button(job.running ? "View import progress" : "View last import",() => view("results"),"collection-link"));
    const run = button(importing ? "Starting import…" : "Import files", () => startJob({paths:[...staged],destination:[...destination]}), "primary");
    run.disabled = !staged.length || importing || job?.running;
    form.append(actions(run,button("Cancel",() => { staged = []; cancelDetail(); })));
    detail.append(form);
  }
  async function startJob(body) {
    if (importing) return;
    importing = true;
    clearTimeout(pollTimer);
    ++pollGeneration;
    if (mode === "import" || mode === "results") renderDetail();
    try {
      const started = await api("/api/import",body);
      if (body.paths) staged = [];
      job = started;
      view("results");
      if (!started.running) await refresh();
      else schedulePoll();
    } catch (e) {
      if (e.status === 409) {
        await pollStatus();
        view("results");
        notice(e.message + (staged.length ? " Your selection is still queued." : ""));
      } else {
        notice(e.message);
        await pollStatus();
      }
    } finally {
      importing = false;
      if (mode === "import") renderDetail();
      const retry = detail.querySelector("[data-retry-import]");
      if (retry) retry.disabled = false;
    }
  }
  function fileOutcome(record) {
    if (record.error) return record.error;
    const parts = [record.unchanged ? "Unchanged" : "Imported"];
    if (Number.isInteger(record.count)) parts.push(countLabel(record.count,"passage"));
    if (record.index_status && record.index_status !== "complete") parts.push("Indexing " + record.index_status);
    if (record.folder) parts.push(folderLabel(record.folder));
    return parts.join(" · ");
  }
  function renderResults() {
    const files = job?.files || [], failures = files.filter(f=>f.error).length;
    const failed = Boolean(job?.error || failures);
    const title = job?.running ? "Import in progress" : failed ? "Import finished with issues" : "Import complete";
    detailHeader(title,folderLabel(job?.destination || destination));
    const results = el("div",undefined,"collection-results");
    if (job?.running) {
      const progress = el("progress");
      progress.setAttribute("aria-label","Import progress");
      if (job.total) { progress.max = job.total; progress.value = files.length; }
      const summary = job.total ? files.length + " of " + countLabel(job.total,"file") + " processed" : "Scanning selected paths…";
      results.append(progress,el("p",summary,"collection-meta"));
      if ($("collectionImportAnnouncement").textContent !== summary) $("collectionImportAnnouncement").textContent = summary;
      if (job.current) results.append(el("p",job.current,"collection-meta"));
    } else {
      const unchanged = files.filter(f => !f.error && f.unchanged).length;
      results.append(el("p",(files.length-failures-unchanged) + " imported · " + unchanged + " unchanged · " + failures + " failed", "collection-meta"));
    }
    if (job?.skipped) results.append(el("p",countLabel(job.skipped,"unsupported file") + " skipped.","collection-meta"));
    if (job?.error) results.append(el("p",job.error,"collection-meta"));
    const list = el("div",undefined,"collection-list");
    for (const file of files) {
      const path = file.key || file.path;
      const item = itemsByPath.get(path);
      let link = null;
      if (!file.error && !item?.trashed && (item || (job.running && file.key))) {
        link = button("View file",async () => {
          if (!item && !(await refresh({redraw:false}))) return;
          const current = itemsByPath.get(path);
          if (current && !current.trashed) select(itemKey(current.id));
          else notice("This file is no longer in the active collection.");
        }, "collection-link");
      }
      list.append(listRow(file.path,fileOutcome(file),null,null,link));
    }
    results.append(list);
    const done = button("Done", () => {
      if (staged.length) { view("import"); return; }
      const key = folderKey(job?.destination || destination);
      select(folderChildren.has(key) ? key : rootKey);
    });
    if (!job?.running && failed && job.id) {
      const retry = button("Retry import", () => startJob({retry:job.id}), "primary");
      retry.dataset.retryImport = "true";
      retry.disabled = importing;
      results.append(actions(retry,done));
    } else results.append(actions(done));
    detail.append(results);
  }
  function schedulePoll() {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(pollStatus,650);
  }
  async function pollStatus() {
    clearTimeout(pollTimer);
    const request = ++pollGeneration;
    try {
      const result = await api("/api/import");
      if (request !== pollGeneration) return;
      const prior = job;
      job = result;
      if (prior?.running && !job.running) {
        await refresh();
        notice(job.error || job.files?.some(f=>f.error) ? "Import finished with issues." : "Import complete.",
          "View results",() => view("results"));
      } else if (mode === "results" && (prior?.id !== job.id || prior?.running !== job.running ||
        prior?.current !== job.current || prior?.total !== job.total || prior?.files.length !== job.files.length)) {
        const active = document.activeElement;
        const previousText = detail.contains(active) ? active.textContent : null;
        renderDetail();
        if (previousText) [...detail.querySelectorAll("button")].find(b => b.textContent === previousText)?.focus({preventScroll:true});
      }
      else if (mode === "import" && !prior && hasJob() && !detail.contains(document.activeElement)) renderDetail();
      if (job.running) schedulePoll();
    } catch (e) {
      if (request !== pollGeneration) return;
      notice("Could not load import status. " + e.message,"Retry",pollStatus);
    }
  }
  section.addEventListener("keydown", e => {
    if (e.key !== "Escape" || operation?.busy) return;
    if (["tags","move","delete","folder","import","results"].includes(mode)) cancelDetail();
    else if (section.dataset.detail === "true" && narrow.matches) back();
    else return;
    e.preventDefault();
  });
  window.archiveCollection = {
    refresh,
    sidebarCollapsed: () => sidebarCollapsed,
    setSidebarCollapsed,
    editorFolderOpen(parts) { return editorFolders.get(folderKey(parts)); },
    setEditorFolderOpen(parts, open) {
      editorFolders.set(folderKey(parts), open);
      savePreference("editor-folders", Object.fromEntries(editorFolders));
    },
    async enter() {
      const loaded = await refresh();
      if (loaded && mode === "import" && !detail.childElementCount) renderDetail();
      await pollStatus();
    },
    find(path) { return itemsByPath.get(path); },
    focusItem(path) {
      if (section.hidden) return false;
      const item = this.find(path);
      if (!item || item.trashed) return false;
      if (mode === "pages") {
        const row = [...detail.querySelectorAll("button.collection-record")].find(b => b.dataset.path === path);
        if (row) { row.focus({preventScroll:true}); return true; }
      }
      select(itemKey(item.id), {panel:narrow.matches, focus:true});
      return true;
    }
  };
})();
