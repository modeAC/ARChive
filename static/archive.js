const $ = id => document.getElementById(id);
const nameOf = path => path.split(/[\\/]/).pop();
async function updateModelStatus() {
  const indicator = $("modelStatus");
  if (!indicator) return;
  if (!document.hidden) {
    let state = "unknown";
    try {
      const {online} = await api("/api/model-status");
      state = online ? "online" : "offline";
    } catch {
      // The archive itself may be unreachable.
    }
    if (indicator.dataset.state !== state) {
      indicator.dataset.state = state;
      indicator.textContent = state === "unknown" ? "Chat model status unknown" : "Chat model " + state;
    }
  }
  setTimeout(updateModelStatus, 10000);
}
updateModelStatus();
function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
async function api(url, data) {
  const options = data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  };
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || response.statusText);
  return result;
}
const compactCollection = matchMedia("(max-width: 840px)");
const collectionButton = node("button", "Collection");
collectionButton.dataset.view = "collection";
collectionButton.setAttribute("aria-controls", "collectionPanel");
document.querySelector("nav").append(collectionButton);

function show(view) {
  for (const b of document.querySelectorAll("[data-view]")) {
    const active = b.dataset.view === view;
    if (b !== collectionButton) $(b.dataset.view).hidden = !active;
    if (active) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  if (view === "chat") $("turns").scrollTop = $("turns").scrollHeight;
  if (view === "collection") $("collectionPanel").open = true;
  if (compactCollection.matches) window.scrollTo(0, 0);
}
for (const button of document.querySelectorAll("[data-view]")) {
  const view = button.dataset.view;
  const heading = $(view)?.querySelector("h1");
  if (heading) heading.textContent = button.textContent.trim();
  button.onclick = () => show(view);
}
compactCollection.addEventListener("change", () => {
  if (!compactCollection.matches && collectionButton.hasAttribute("aria-current")) show("search");
});

async function read(path, chunks = []) {
  const dialog = $("reader");
  if (!dialog.open) dialog.showModal();
  $("readerName").textContent = nameOf(path);
  $("readerPath").textContent = path;
  $("original").hidden = true;
  $("passages").textContent = "Loading passages…";

  const url = "/api/document?" + new URLSearchParams({path});
  const requestId = dialog.dataset.request = crypto.randomUUID();
  try {
    const doc = await api(url);
    if (dialog.dataset.request !== requestId) return;
    $("original").href = url + "&original=1";
    $("original").hidden = !doc.original;

    const parts = doc.rows.map(row => {
      const p = node("p");
      p.append(node("span", row.chunk_id, "chunk"), document.createTextNode(row.text));
      if (chunks.includes(row.chunk_id)) p.className = "selected";
      return p;
    });
    $("passages").replaceChildren(...parts);
    dialog.scrollTop = 0;
    dialog.querySelector(".selected")?.scrollIntoView({block:"center"});
  } catch (e) { if (dialog.dataset.request === requestId) $("passages").textContent = e.message; }
}
$("closeReader").onclick = () => $("reader").close();
function chunkLabel(hit) {
  const ids = hit.chunk_ids;
  return ids?.length > 1 ? ids[0] + "–" + ids[ids.length - 1] : hit.chunk_id;
}
function row(hit) {
  const b = node("button", undefined, "row"), details = node("span", undefined, "details");
  details.append(node("span", hit.filename || nameOf(hit.path), "name"),
    node("span", hit.chunk_id ? chunkLabel(hit) : hit.filename ? [hit.path, hit.language].filter(Boolean).join(" · ") : hit.count + (hit.count === 1 ? " passage" : " passages"), "chunk"));
  if (Number.isFinite(hit.similarity)) details.append(node("span", "Cosine similarity " + hit.similarity.toFixed(3), "chunk"));
  if (hit.passage) details.append(node("span", hit.passage, "snippet"));
  b.append(node("span", nameOf(hit.path).split(".").pop().toUpperCase(), "filetype"), details, node("span", "›", "arrow"));
  b.title = hit.path;
  b.onclick = () => read(hit.path, hit.chunk_ids || [hit.chunk_id]);
  return b;
}
function collectionTree(docs) {
  const folder = () => ({folders: new Map(), files: []});
  const root = folder();
  const previous = new Map([...$("library").querySelectorAll("details")].map(d => [d.dataset.path, d.open]));
  for (const doc of docs) {
    let parent = root;
    for (const part of doc.folders) {
      if (!parent.folders.has(part)) parent.folders.set(part, folder());
      parent = parent.folders.get(part);
    }
    parent.files.push(doc);
  }

  function branches(parent, prefix) {
    const list = document.createDocumentFragment();
    for (const name of [...parent.folders.keys()].sort((a, b) => a.localeCompare(b))) {
      let child = parent.folders.get(name);
      const parts = [...prefix, name];
      const label = [name];
      while (!child.files.length && child.folders.size === 1) {
        const [next, nested] = child.folders.entries().next().value;
        parts.push(next);
        label.push(next);
        child = nested;
      }

      const detail = node("details", undefined, "folder");
      detail.dataset.path = JSON.stringify(parts);
      detail.open = previous.get(detail.dataset.path) ?? !prefix.length;
      const title = label.join("/").replace(/^\/{2}/, "/");
      const children = node("div", undefined, "folder-children");
      children.append(branches(child, parts));
      detail.append(node("summary", title), children);
      list.append(detail);
    }
    for (const file of parent.files) list.append(row(file));
    return list;
  }
  return branches(root, []);
}

async function library() {
  try {
    const docs = await api("/api/library");
    $("libraryCount").textContent = docs.length + (docs.length === 1 ? " file" : " files");
    $("library").replaceChildren(collectionTree(docs));
    if (!docs.length) {
      const start = node("button", "Import a file or folder");
      start.onclick = () => { show("import"); $("path").focus(); };
      $("library").append(node("p", "Your collection is empty.", "empty"), start);
    }
  } catch (e) { $("library").textContent = e.message; }
}
function groupedResults(hits) {
  // Retrieval order includes filename boosts and fallback priority across score types.
  const documents = new Map();
  for (const hit of hits) {
    if (!documents.has(hit.path)) documents.set(hit.path, new Map());
    const chunks = documents.get(hit.path);
    if (!chunks.has(hit.chunk_id)) chunks.set(hit.chunk_id, hit);
  }

  return Array.from(documents, ([path, chunks]) => {
    const scored = hit => Number.isFinite(hit.similarity) || Number.isFinite(hit.fts_score);
    // A neighbor window is in reading order. Put the scored anchor before its context.
    const ranked = [...chunks.values()].sort((a, b) => Number(scored(b)) - Number(scored(a)));
    const seenText = new Set();
    const ordered = ranked.filter(hit => {
      const text = hit.passage?.trim().replace(/\r\n/g, "\n");
      if (!text) return true;
      if (seenText.has(text)) return false;
      seenText.add(text);
      return true;
    });

    const group = node("article", undefined, "result-document");
    const heading = node("h3", nameOf(path));
    group.append(heading, node("div", path, "result-path"));
    function excerpt(hit) {
      const button = node("button", undefined, "excerpt");
      const info = node("span", undefined, "excerpt-meta");
      let metric = "Adjacent context";
      if (Number.isFinite(hit.similarity)) metric = (hit.chunk_ids?.length > 1 ? "Group max cosine " : "Cosine ") + hit.similarity.toFixed(3);
      else if (Number.isFinite(hit.fts_score)) metric = "FTS score " + hit.fts_score.toFixed(2);
      else if (!("fts_score" in hit)) metric = "Score unavailable";
      info.append(node("span", chunkLabel(hit)), node("span", metric));
      button.append(info, node("span", hit.passage, "excerpt-text"));
      button.title = "Read " + nameOf(path) + " at " + chunkLabel(hit);
      button.onclick = () => read(path, hit.chunk_ids || [hit.chunk_id]);
      return button;
    }

    group.append(excerpt(ordered[0]));
    if (ordered.length > 1) {
      const more = node("details", undefined, "more-excerpts");
      const n = ordered.length - 1;
      more.append(node("summary", n + (n === 1 ? " more excerpt" : " more excerpts")),
                  ...ordered.slice(1).map(excerpt));
      group.append(more);
    }
    return group;
  });
}
function agentAnswer(turn) {
  if (!turn.catalog) return turn.answer;
  const {total} = turn.catalog;
  const matches = total + (total === 1 ? " matching document" : " matching documents");
  return matches;
}
function catalogReferences(catalog) {
  if (!catalog.documents.length) return [];
  const refs = node("div", undefined, "catalog-references");
  refs.setAttribute("role", "group");
  refs.setAttribute("aria-label", "Matching files");
  const fileButton = doc => {
    const duplicate = catalog.documents.some(other => other.path !== doc.path && other.filename === doc.filename);
    const label = duplicate ? doc.path : doc.filename || nameOf(doc.path);
    const button = node("button", label, "source");
    button.type = "button";
    button.title = doc.path;
    button.setAttribute("aria-label", "Open " + doc.path);
    button.onclick = () => read(doc.path);
    return button;
  };
  const visible = catalog.op === "count" ? 1 : 3;
  refs.append(...catalog.documents.slice(0, visible).map(fileButton));
  const rest = catalog.documents.slice(visible);
  if (rest.length) {
    const more = node("details");
    more.append(node("summary", "Show more files (" + rest.length + ")"), ...rest.map(fileButton));
    refs.append(more);
  }
  if (catalog.documents.length < catalog.total) {
    refs.append(node("small", "References limited to " + catalog.documents.length + " of " + catalog.total + " matches."));
  }
  return [refs];
}
function citationButton(citation) {
  const b = node("button", nameOf(citation.path) + " · " + citation.chunk_id, "source");
  b.onclick = () => read(citation.path, [citation.chunk_id]);
  return b;
}
const chatPanel = document.querySelector(".chat-tools");
chatPanel.append($("turns"), $("chatForm"), $("chatStatus"));
$("chatForm").append($("chatForm").querySelector(".options"));
const resetChat = $("reset");
resetChat.textContent = "↺";
resetChat.type = "button";
resetChat.title = "Reset chat";
resetChat.setAttribute("aria-label", "Reset chat");
$("chatForm").querySelector(".entry").append(resetChat);
$("question").rows = 1;
$("question").placeholder = "Message…";
resetChat.disabled = true;

function chatQuestion(text) {
  const question = node("div", undefined, "chat-question");
  question.append(node("h3", "You"), node("p", text));
  return question;
}
function searchDetails(turn) {
  const details = node("details", undefined, "search-details");
  details.append(node("summary", "Search details"));
  const labels = {
    vector_search: "Semantic search over document chunks",
    keyword_search: "Full-text keyword search over document chunks",
    search_documents: turn.catalog?.op === "count" ? "Metadata search · Count files" : "Metadata search · List files"
  };
  for (const tool of turn.search_tools) {
    const line = node("div", undefined, "search-step");
    line.append(node("span", labels[tool] || "Search tool"), node("code", tool));
    details.append(line);
  }
  if (!turn.search_tools.length) details.append(node("p", "No new search ran for this reply."));
  if (turn.catalog) {
    const criteria = [...(turn.catalog.within || []), turn.catalog.filters || {}];
    for (const filters of criteria) {
      for (const [key, value] of Object.entries(filters)) {
        details.append(node("div", key.replaceAll("_", " ") + " = " + value));
      }
    }
  }
  return details;
}
function renderTurns(turns) {
  resetChat.disabled = !turns.length;
  $("turns").replaceChildren();
  for (const turn of turns) {
    const block = node("div", undefined, "turn");
    const answer = node("div", undefined, "answer");
    answer.append(node("h3", "ARChive"), node("p", agentAnswer(turn)));
    block.append(chatQuestion(turn.query), answer);
    if (turn.citation) block.append(citationButton(turn.citation));
    if (turn.catalog) block.append(...catalogReferences(turn.catalog));
    if (turn.search_tools) block.append(searchDetails(turn));
    block.append(...groupedResults(turn.hits));
    $("turns").append(block);
  }

  const latest = $("turns").lastElementChild;
  if (latest) $("turns").scrollTop += latest.getBoundingClientRect().top - $("turns").getBoundingClientRect().top;
}
function submit(formId, statusId, task) {
  $(formId).onsubmit = async event => {
    event.preventDefault();
    const button = $(formId).querySelector(".primary");
    button.disabled = true;
    try { await task(); }
    catch (e) { $(statusId).textContent = e.message; }
    finally { button.disabled = false; }
  };
}
$("documentFilters").oninput = () => {
  const active = [...$("documentFilters").querySelectorAll("input")].filter(input => input.value.trim()).length;
  $("filterCount").textContent = active ? " · " + active + " active" : "";
};
for (const radio of document.querySelectorAll("[name=mode]")) {
  radio.onchange = () => {
    $("agentQuotesLabel").hidden = radio.value !== "agent";
    $("agentPassagesLabel").hidden = radio.value !== "agent";
    const fullText = radio.value === "fts";
    $("similarity").disabled = fullText;
    $("similarityHelp").textContent = fullText ? "Full-text search ranks keyword matches." :
      "Cosine similarity ranges from −1 to 1. Higher values require a closer vector match. Leave blank to include all scores.";
  };
}
submit("searchForm","searchStatus",async () => {
  const started = performance.now();
  function showTiming(count, label, shown = count) {
    const ms = performance.now() - started;
    const duration = ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " s";
    const prefix = shown < count ? `Showing ${shown} of ` : "";
    $("searchStatus").textContent = `${prefix}${count} ${count === 1 ? "document" : "documents"} · ${label} · ${duration}`;
  }

  const mode = document.querySelector("[name=mode]:checked").value;
  const maxDocs = $("maxDocs").valueAsNumber;
  $("results").replaceChildren();
  $("searchStatus").textContent = "Searching…";
  const filters = {};
  for (const input of $("documentFilters").querySelectorAll("input")) {
    if (input.value.trim()) filters[input.name] = input.value.trim();
  }
  if (!$("query").value.trim()) {
    if (!Object.keys(filters).length) throw Error("Enter a query or a document filter.");
    const docs = await api("/api/documents?" + new URLSearchParams(filters));
    const visible = docs.slice(0, maxDocs);
    $("results").append(...visible.map(row));
    showTiming(docs.length, "Metadata", visible.length);
    return;
  }

  const verified = $("agentQuotes").checked;
  const passageMode = $("agentPassages").value;
  const result = await api("/api/search", {
    passage_mode: passageMode, verified_quotes: verified,
    query: $("query").value, mode, filters, include_excerpts: true, max_documents: maxDocs,
    min_similarity: mode === "fts" || !$("similarity").value ? null : $("similarity").valueAsNumber
  });

  const count = result.catalog?.total ?? new Set(result.hits.map(hit => hit.path)).size;
  if (mode === "agent") {
    const next = node("button","Continue in chat →");
    next.onclick = async () => {
      try { renderTurns(await api("/api/conversation",{action:"continue", search_id:result.search_id})); $("chatPassages").value = passageMode; $("chatQuotes").checked = verified; show("chat"); next.disabled = true; }
      catch (e) { $("searchStatus").textContent = e.message; }
    };
    $("results").append(node("h2","Answer"), node("p",agentAnswer(result),"answer"));
    if (result.citation) $("results").append(citationButton(result.citation));
    if (result.catalog) $("results").append(...catalogReferences(result.catalog));
    $("results").append(next);
  }
  $("results").append(...groupedResults(result.hits));
  showTiming(count, {vector:"Vector",fts:"Full text",agent:"Agent"}[mode]);
});
submit("chatForm","chatStatus",async () => {
  $("chatStatus").textContent = "Reading your question…";
  resetChat.disabled = true;
  const question = $("question").value;
  const pending = node("div", undefined, "turn");
  pending.append(chatQuestion(question));
  $("turns").append(pending);
  $("turns").scrollTop = $("turns").scrollHeight;
  $("question").value = "";
  try {
    await api("/api/search",{mode:"chat",query:question, passage_mode:$("chatPassages").value, verified_quotes:$("chatQuotes").checked});
    renderTurns(await api("/api/conversation"));
    $("chatStatus").textContent = "";
  } catch (error) {
    pending.remove();
    if (!$("question").value) $("question").value = question;
    throw error;
  } finally {
    resetChat.disabled = !$("turns").childElementCount;
  }
});
resetChat.onclick = async () => {
  if (!window.confirm("Clear all messages in this conversation?")) return;
  const send = $("chatForm").querySelector(".primary");
  resetChat.disabled = send.disabled = true;
  try {
    renderTurns(await api("/api/conversation", {action: "reset"}));
    $("chatStatus").textContent = "Conversation cleared.";
    $("question").focus();
  } catch (e) {
    $("chatStatus").textContent = e.message;
    resetChat.disabled = false;
  } finally {
    send.disabled = false;
  }
};
let timer;
async function importStatus(job) {
  clearTimeout(timer);
  $("importForm").querySelector("button").disabled = job.running;
  $("importProgress").hidden = !job.running;
  if (job.running) {
    $("importProgress").max = job.total || 1;
    if (job.total) $("importProgress").value = job.files.length;
    else $("importProgress").removeAttribute("value");
  }
  $("importStatus").textContent = job.error || (job.running ? "Indexing " + (job.current || "folder…") :
    job.files.length ? "Import finished." : "");
  $("importFiles").replaceChildren(...job.files.map(f => node("p", nameOf(f.path) + " — " +
    (f.error || (f.unchanged ? "Unchanged · " : "") + f.count + (f.count === 1 ? " passage" : " passages")),"row")));
  if (job.running) timer = setTimeout(async () => {
    try { await importStatus(await api("/api/import")); }
    catch (e) { $("importStatus").textContent = e.message; $("importForm").querySelector("button").disabled = false; }
  },600);
  else if (job.files.length) await library();
}
$("importForm").onsubmit = async e => {
  e.preventDefault();
  try { await importStatus(await api("/api/import",{path:$("path").value})); }
  catch (err) { $("importStatus").textContent = err.message; }
};
library();
api("/api/conversation").then(renderTurns).catch(e => $("chatStatus").textContent = e.message);
api("/api/import").then(importStatus).catch(e => $("importStatus").textContent = e.message);
