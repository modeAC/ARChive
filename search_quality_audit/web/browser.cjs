/* Run the real Search/Chat form and reader in Chromium against probe.py's Flask client. */
const {chromium} = require("playwright");
const {spawn} = require("node:child_process");
const {writeFileSync} = require("node:fs");
const {join} = require("node:path");
const {createInterface} = require("node:readline");

const west = "casebook/allowed/west/guide.md";
const east = "casebook/allowed/east/guide.md";
const hidden = "casebook/allowed/zeta/April notes - draft (3).md";
const texts = new Map([[east, "The service code is ochre."], [west, "The service code is umber."],
                       [hidden, "The service code is opal."]]);
const env = process.env;

async function main() {
  const browser = await chromium.launch({
    executablePath: env.CHROME_BIN || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless: true, args: ["--disable-background-networking"],
  });
  const child = spawn(env.PYTHON || "python", [join(__dirname, "probe.py"), "--bridge"], {
    stdio: ["pipe", "pipe", "inherit"], env: {...env, PYTHONDONTWRITEBYTECODE: "1"}
  });
  const waiting = new Map();
  createInterface({input: child.stdout}).on("line", line => {
    const response = JSON.parse(line);
    waiting.get(response.id).resolve(response);
    waiting.delete(response.id);
  });
  child.once("exit", code => {
    for (const {reject} of waiting.values()) reject(new Error("Flask bridge exited " + code));
    waiting.clear();
  });
  const cases = [], requests = [];
  let sequence = 0;
  const page = await browser.newPage();
  page.setDefaultTimeout(10000);
  const origin = "http://localhost";
  await page.route("**/*", async route => {
    const request = route.request(), url = new URL(request.url());
    if (url.origin !== origin) return route.abort();
    const method = request.method();
    const entry = {id: ++sequence, url: url.pathname + url.search, method, body: request.postData()};
    if (method === "POST" && entry.body) requests.push({url: url.pathname, body: JSON.parse(entry.body)});
    const reply = new Promise((resolve, reject) => waiting.set(entry.id, {resolve, reject}));
    child.stdin.write(JSON.stringify(entry) + "\n");
    const {status, type, body} = await reply;
    await route.fulfill({status, contentType: type, body: Buffer.from(body, "base64")});
  });
  function record(id, expected, observed, extra={}) {
    cases.push({case: id, passed: JSON.stringify(expected) === JSON.stringify(observed),
                expected, observed, ...extra});
  }
  async function submitSearch(question) {
    await page.locator("button[data-view=search]").click();
    await page.locator("#query").fill(question);
    const next = page.waitForResponse(r => r.url() === origin + "/api/search");
    await page.locator("#searchForm .primary").click();
    const result = await (await next).json();
    await page.locator("#results", {has: page.getByRole("button", {name: "Continue in chat"})}).waitFor();
    return result;
  }
  async function follow(question) {
    await page.locator("#question").fill(question);
    await page.locator("#chatForm .primary").click();
    await page.locator("#turns .turn").last().locator(".answer").waitFor();
  }
  async function openFile(button) {
    await button.click();
    await page.locator("#passages p").first().waitFor();
    const observed = [
      await page.locator("#readerPath").textContent(),
      await page.locator("#passages p").first().textContent(),
      await page.locator("#passages p.selected").count(),
    ];
    const url = new URL(await page.locator("#original").getAttribute("href"), origin);
    observed.push(url.searchParams.get("path"));
    await page.locator("#closeReader").click();
    return observed;
  }
  try {
    await page.goto(origin);
    await page.getByRole("radio", {name: "Ask agent"}).check();
    await page.locator("summary").filter({hasText: "Document filters"}).click();
    await page.locator('input[name=path]').fill("casebook/allowed/");
    await page.locator("summary").filter({hasText: "Search options"}).click();
    await page.locator("#maxDocs").fill("1");
    await page.locator("#similarity").fill("0.8");
    await page.locator("#agentQuotes").check();
    await page.locator("#agentPassages").selectOption("best");
    const first = await submitSearch("List English files.");
    const summary = await page.locator("#results .catalog-references small").textContent();
    record("agent_max_1_total_3", [3, 1, "References limited to 1 of 3 matches."],
      [first.catalog.total, await page.locator("#results .catalog-references button").count(), summary]);
    await page.getByRole("button", {name: "Continue in chat"}).click();
    await page.locator("#chat").waitFor();
    record("continued_chat_controls", ["best", true], [await page.locator("#chatPassages").inputValue(),
      await page.locator("#chatQuotes").isChecked()]);
    await follow("What service code do those files mention?");
    const citation = page.locator("#turns .turn").last().locator("button.source");
    record("chat_citation_click_hidden_match", [hidden, "c0"+texts.get(hidden), 1, hidden],
      await openFile(citation));
    const outbound = requests.slice(-3).map(r => {
      const body = {...r.body}; delete body.search_id;
      return [r.url, body];
    });
    // Observe exactly what traveled over the wire, including omitted Chat controls.
    record("form_wire_fields", [1, 0.8, "casebook/allowed/", "continue", false, false, false],
      [outbound[0][1].max_documents, outbound[0][1].min_similarity, outbound[0][1].filters.path,
       outbound[1][1].action, "filters" in outbound[2][1], "max_documents" in outbound[2][1],
       "min_similarity" in outbound[2][1]], {outbound});
    await page.locator("button[data-view=search]").click();
    await page.locator("#maxDocs").fill("4");
    await page.locator("#similarity").fill("");
    await submitSearch("List files named guide.md.");
    for (const path of [east, west]) {
      const button = page.locator("#results").getByRole("button", {name: "Open "+path, exact:true});
      const label = await button.textContent();
      record("duplicate_catalog_click_"+path.split("/")[2], [path, path, "c0"+texts.get(path), 0, path],
        [label, ...await openFile(button)]);
    }
    await page.locator("#maxDocs").fill("1");
    await page.locator("#agentQuotes").uncheck();
    for (const [kind, query, path] of [
      ["quoted", "Name the file about umber with a quoted file reference.", west],
      ["unquoted", "Name the file about umber with an unquoted file reference.", west],
      ["quoted_basename", "Name the opal file using its quoted filename.", hidden],
      ["bare_basename", "Name the opal file using its bare filename.", hidden]]) {
      await submitSearch(query);
      const searchAnswer = page.locator("#results > p.answer");
      const expectedLink = 1;
      record("ordinary_prose_in_agent_"+kind, expectedLink,
        await searchAnswer.locator("a,button").count(), {text: await searchAnswer.textContent()});
      const hit = page.locator("#results .result-document").filter({hasText:path}).locator("button.excerpt");
      record("ordinary_prose_evidence_click_"+kind, [path, "c0"+texts.get(path), 1, path],
        await openFile(hit));
      await page.getByRole("button", {name: "Continue in chat"}).click();
      await follow(query);
      const chatAnswer = page.locator("#turns .turn").last().locator(".answer");
      record("ordinary_prose_in_chat_"+kind, expectedLink,
        await chatAnswer.locator("a,button").count(), {text: await chatAnswer.locator("p").textContent()});
    }
    await page.locator("button[data-view=search]").click();
    await page.locator("#agentQuotes").check();
    await submitSearch("Name the file about umber with a quoted file reference.");
    record("agent_verified_duplicate_citation", [west, "c0"+texts.get(west), 1, west],
      await openFile(page.locator("#results > button.source")));
    await page.getByRole("button", {name: "Continue in chat"}).click();
    await page.locator("#chatForm details summary").click();
    await page.locator("#chatQuotes").uncheck();
    await page.locator("#chatPassages").selectOption("merged");
    await follow("Name the file about umber with an unquoted file reference.");
    record("merged_chat_without_exact_quote_option", [west, "c0"+texts.get(west), 1, west],
      await openFile(page.locator("#turns .turn").last().locator("button.source")));
    await page.locator("button[data-view=search]").click();
    await page.locator("#query").fill("");
    for (const [id, path, limit, shown, summary] of [
      ["document_limit", "casebook/allowed/", 1, 1, "Showing 1 of 4 documents"],
      ["all", "casebook/allowed/", 4, 4, "4 documents"],
      ["single", east, 4, 1, "1 document"],
      ["empty", "no-such-folder", 4, 0, "0 documents"],
    ]) {
      await page.locator("input[name=path]").fill(path);
      await page.locator("#maxDocs").fill(String(limit));
      await page.locator("#searchForm .primary").click();
      await page.waitForFunction(() => document.getElementById("searchStatus").textContent.includes(" · Metadata · "));
      const rows = page.locator("#results > button.row");
      const status = await page.locator("#searchStatus").textContent();
      record("filter_only_browse_"+id, [shown, summary], [await rows.count(), status.split(" · ")[0]]);
      if (id === "single") {
        record("filter_only_browse_reader", [east, "c0"+texts.get(east), 0, east], await openFile(rows.first()));
      }
    }
    const output = JSON.stringify(cases, null, 2) + "\n";
    if (process.argv[2]) writeFileSync(process.argv[2], output); else process.stdout.write(output);
  } finally {
    child.stdin.end();
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
