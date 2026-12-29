// The product frontend with a memoized transcript list (MeetingApp.tsx patched in memory), for uihost.
// (The meter variant of the first report is in the product now.)
//   npx vite build --config scripts/meeting-profile/vite.proto.config.mjs --outDir <dir>
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react-swc";
import { resolve } from "path";

const root = resolve(import.meta.dirname, "../..");
const swap = (s, from, to) => {
  if (s.split(from).length !== 2) throw new Error(`expected exactly once: ${from}`);
  return s.replace(from, () => to);
};
const patch = {
  name: "meeting-proto",
  enforce: "pre",
  transform(code, id) {
    if (!id.endsWith("/src/MeetingApp.tsx")) return;
    // The transcript only re-renders when a line is added, not on every status poll.
    const i = code.indexOf("lines.map((line) => {");
    const end = "\n              })\n";
    const j = code.indexOf(end, i) + end.length;
    const list = code.slice(i, j).trimEnd();
    code = code.slice(0, i) + "<TranscriptLines lines={lines} />\n" + code.slice(j);
    code = swap(code, "export default function MeetingApp() {",
      `const TranscriptLines = memo(function TranscriptLines({ lines }: { lines: MeetingLine[] }) {\n  return <>{${list}}</>;\n});\n\nexport default function MeetingApp() {`);
    code = swap(code, "import { useEffect, useRef, useState }", "import { memo, useEffect, useRef, useState }");
    code = swap(code, "MeetingItemKind, MeetingSource,", "MeetingItemKind, MeetingLine, MeetingSource,");
    return code;
  },
};
export default defineConfig({ root, plugins: [patch, react()], build: { emptyOutDir: true, rollupOptions: { input: { meeting: resolve(root, "meeting.html") } } } });
