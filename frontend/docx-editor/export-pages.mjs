import {readFile} from "node:fs/promises";
import {exportMarkdown} from "@docx-editor.dev/docx-to-markdown";

// Only bundled font and WASM assets can be used by the local layout process.
const readResource = globalThis.fetch;
globalThis.fetch = (input, init) => {
  const url = typeof input === "string" || input instanceof URL ? input : input.url;
  if (/^https?:/i.test(url)) throw new Error("Remote Word resources are disabled.");
  return readResource(input, init);
};

try {
  const result = await exportMarkdown(await readFile(process.argv[2]), {
    displayMode: "proposed", images: false, resourceTimeoutMs: 15000,
  });
  const pages = result.pages.map(page => [
    page.headerMarkdown, page.markdown, page.footerMarkdown,
  ].filter(text => text?.trim()).map(text => text.trim()).join("\n\n"));
  process.stdout.write(JSON.stringify({pages, warnings: result.warnings.map(warning => warning.code)}));
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
