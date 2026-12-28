// The product frontend with MeetingApp.tsx patched in memory, for uihost.
//   VARIANT=memo|meter|both npx vite build --config scripts/meeting-profile/vite.proto.config.mjs --outDir <dir>
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react-swc";
import { resolve } from "path";

const root = resolve(import.meta.dirname, "../..");
const variant = process.env.VARIANT ?? "both";
const swap = (s, from, to) => {
  if (s.split(from).length !== 2) throw new Error(`expected exactly once: ${from}`);
  return s.replace(from, () => to);
};
const patch = {
  name: "meeting-proto",
  enforce: "pre",
  transform(code, id) {
    if (!id.endsWith("/src/MeetingApp.tsx")) return;
    if (variant !== "meter") {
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
    }
    if (variant !== "memo") {
      // Meter: a compositor-only transform, no 100 ms width transition per poll.
      code = swap(code, "h-full rounded-full transition-all duration-100", "h-full w-full origin-left rounded-full");
      code = swap(code, "width: `${Math.min(1, Math.max(0, level)) * 100}%`", "transform: `scaleX(${Math.min(1, Math.max(0, level))})`");
    }
    return code;
  },
};
export default defineConfig({ root, plugins: [patch, react()], build: { emptyOutDir: true, rollupOptions: { input: { meeting: resolve(root, "meeting.html") } } } });
