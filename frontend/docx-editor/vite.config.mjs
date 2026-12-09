import {defineConfig} from "vite";
import {cpSync, existsSync, mkdirSync, readdirSync} from "node:fs";
import path from "node:path";

const outDir = "../../static/docx-editor";

// Keep upstream notices alongside the assets served by Flask.
function notices() {
  return {name: "editor-notices", writeBundle() {
    const packages = new Set();
    for (const id of this.getModuleIds()) {
      const match = id.match(/.*\/node_modules\/((?:@[^/]+\/)?[^/]+)/);
      if (match) packages.add(match[1]);
    }
    for (const name of packages) {
      const dir = path.join("node_modules", name);
      if (!existsSync(dir)) continue;
      const dest = path.join(outDir, "licenses", name);
      mkdirSync(dest, {recursive:true});
      for (const file of readdirSync(dir).filter(f => /^(licen[sc]e|copying|notice|third.party.notices|package.json)/i.test(f)))
        cpSync(path.join(dir,file), path.join(dest,file), {recursive:true});
    }
  }};
}
export default defineConfig({
  base: "./", plugins: [notices()],
  build: {outDir, emptyOutDir: true, manifest: true, target: "es2022", assetsInlineLimit: 0,
    rollupOptions: {external: ["pdf-lib", "yjs"]}}
});
