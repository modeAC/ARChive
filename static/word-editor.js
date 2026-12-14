// Own the binary working copy and its isolated editor frame for one reader session.
export async function openWordEditor(path, callbacks, revision) {
  const current = await api("/api/docx/edits", {path, revision});
  const response = await fetch(current.original_url);
  if (!response.ok) throw new Error("Could not load the saved Word file.");
  let original = await response.arrayBuffer();
  const frame = document.createElement("iframe");
  frame.className = "rd-word-frame";
  frame.title = "Edit Word document";
  frame.src = "/static/docx-editor/index.html";
  let editor, exported, target, submitted, submittedGeneration, generation = 0;
  frame.onload = () => {
    try {
      if (!frame.contentWindow.mountArchiveDocx)
        throw new Error("The Word editor assets are unavailable. Run npm ci and npm run build in frontend/docx-editor.");
      editor = frame.contentWindow.mountArchiveDocx(original, current.title, {
        ...callbacks,
        changed() { generation++; exported = null; callbacks.changed(); }
      });
    } catch (err) { callbacks.error(err.message); }
  };
  return {
    current, frame,
    dispose() {
      frame.onload = null;
      // Cached editor bundles predating explicit React teardown lack dispose.
      try { editor?.dispose?.(); }
      finally {
        editor = original = exported = submitted = target = null;
        frame.remove();
      }
    },
    committed(result) {
      original = submitted;
      if (generation === submittedGeneration) generation = 0;
      exported = submitted = target = null;
      Object.assign(current, result);
      editor.rename(current.title);
    },
    get generation() { return generation; },
    insertLink(href, label) { editor.insertLink(href, label); },
    async submit(asCopy, operationId, restoredFrom) {
      if (!editor) throw new Error("Wait for the Word editor to finish opening.");
      if (asCopy && !target) {
        const picked = await api("/api/docx/targets", {session: current.session});
        if (picked.cancelled) return picked;
        target = picked.target;
      }
      // Preserve exact bytes on no-op saves and reuse the same export after a lost reply.
      submittedGeneration = generation;
      submitted = exported || (generation ? await editor.bytes() : original);
      if (generation === submittedGeneration) exported = submitted;
      if (!submitted) throw new Error("Could not export the document. Your draft is still open.");
      const form = new FormData();
      form.set("operation_id", operationId);
      form.set("document", new Blob([submitted]), current.title);
      if (asCopy) form.set("target", target);
      if (restoredFrom) form.set("restored_from", restoredFrom);
      try {
        return await api("/api/docx/edits/" + current.session + "/save", form);
      } catch (err) {
        if (["file_exists","invalid_destination"].includes(err.code)) target = null;
        throw err;
      }
    }
  };
}
