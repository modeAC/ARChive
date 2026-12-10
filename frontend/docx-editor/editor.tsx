import React, {createRef} from "react";
import {createRoot} from "react-dom/client";
import {DocxEditor, type DocxEditorRef, useFonts} from "@docx-editor.dev/react";
import {packagedFonts} from "@docx-editor.dev/fonts";
import "@docx-editor.dev/core/styles/editor.css";
import "./workspace.css";

type Host = {
  changed(): void;
  ready(): void;
  save(asCopy: boolean): void;
  cancel(): void;
};

const ref = createRef<DocxEditorRef>();
const fonts = packagedFonts({loading: "lazy"});
const fit = {type: "fit", fit: "pageWidth", minZoom: 0.32, maxZoom: 1} as const;

// The frame isolates the editor's stylesheet and portals from the Flask reader.
// Each frame owns exactly one working copy, including its undo history.
function mount(source: ArrayBuffer, filename: string, host: Host) {
  document.title = filename;
  const bytes = new Uint8Array(source);
  function Editor() {
    const resolved = useFonts(fonts);
    return <DocxEditor ref={ref} document={bytes} title="" mode="edit" zoomMode={fit}
      fonts={resolved} menu={false} onSave={() => host.save(false)}
      onReady={host.ready} onChange={event => { if (!event.source) host.changed(); }}/>;
  }
  const root = createRoot(document.getElementById("editor")!);
  root.render(<Editor/>);
  const onKeyDown = (event: KeyboardEvent) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
      event.preventDefault();
      event.stopImmediatePropagation();
      host.save(event.shiftKey);
    } else if (event.key === "Escape" && !document.querySelector('[role="dialog"],[role="menu"]')) {
      host.cancel();
    }
  };
  document.addEventListener("keydown", onKeyDown, true);
  return {
    dispose() {
      document.removeEventListener("keydown", onKeyDown, true);
      root.unmount();
    },
    rename(name: string) { document.title = name; },
    bytes: () => ref.current?.save(),
    insertLink(href: string, text: string) {
      const result = ref.current?.exec({type: "insertHyperlink", href, text});
      if (!result?.ok) throw new Error("Place the cursor in editable text before inserting the citation.");
    }
  };
}

Object.assign(window, {mountArchiveDocx: mount});
