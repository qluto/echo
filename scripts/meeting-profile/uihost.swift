// CPU / GPU cost of the meeting window (product frontend, mocked backend).
//   swiftc -O -o uihost uihost.swift
//   uihost <dist_dir> <lines> <running|done> <seconds> [poll_ms override] [new line every N s]
// Loads dist/meeting.html in a WKWebView the size of the app's window. Tauri's IPC is
// replaced by a script-message round trip into this process. Prints the pids to sample
// (host, WebContent, GPU process), then marks, then line-event → painted latencies.
// SNAP=<file.png>: also save the window's content half-way (slows that run down; don't measure it).
// The window floats bottom-right without taking focus: WebKit throttles hidden windows.
import AppKit
import WebKit

let a = CommandLine.arguments
let dist = URL(fileURLWithPath: a[1]), lineCount = Int(a[2])!, phase = a[3], secs = Double(a[4])!
let poll = a.count > 5 ? Int(a[5])! : 0, every = a.count > 6 ? Double(a[6])! : 0
let texts = ["不具合は全部で十二件見つかりまして、そのうち九件は修正が終わっています。", "なるほど。", "検索の修正は水曜日までに確認を終えて、木曜日に検証環境へ反映する、という流れでお願いできますか。", "わかりました。水曜日までに確認します。"]
func line(_ i: Int) -> [String: Any] {
  ["id": i + 1, "source": i % 2 == 0 ? "others" : "me", "start": Double(i) * 7.2, "end": Double(i) * 7.2 + 6, "text": texts[i % texts.count]]
}
let began = Date()
func status() -> [String: Any] {
  let t = Date().timeIntervalSince(began)
  return ["phase": phase, "elapsed_seconds": Double(lineCount) * 7.2 + t, "mic_level": abs(sin(t * 3.1)), "system_level": abs(sin(t * 2.3)), "updating": false, "next_update_in": 60 - t.truncatingRemainder(dividingBy: 60)]
}
func items() -> [[String: Any]] {
  (0..<16).map { ["id": "T\($0)", "kind": ["topic", "decision", "action", "open"][$0 % 4], "text": texts[$0 % 4], "change": NSNull(), "updated_round": 1] }
}
func emit(_ s: String) { print(s); fflush(stdout) }

final class Host: NSObject, NSApplicationDelegate, WKURLSchemeHandler, WKScriptMessageHandlerWithReply {
  var window: NSWindow!, web: WKWebView!
  func webView(_ w: WKWebView, start task: WKURLSchemeTask) {
    let u = task.request.url!, f = dist.appendingPathComponent(u.path)
    let types = ["html": "text/html", "js": "text/javascript", "css": "text/css", "svg": "image/svg+xml"]
    let data = (try? Data(contentsOf: f)) ?? Data()
    task.didReceive(HTTPURLResponse(url: u, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": types[f.pathExtension] ?? "application/octet-stream", "Access-Control-Allow-Origin": "*"])!)
    task.didReceive(data); task.didFinish()
  }
  func webView(_ w: WKWebView, stop task: WKURLSchemeTask) {}
  func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage, replyHandler: @escaping (Any?, String?) -> Void) {
    let b = m.body as! [String: Any]
    switch b["cmd"] as! String {
    case "get_meeting_snapshot":
      replyHandler(["phase": phase, "memo_id": 1, "started_at": "", "duration_seconds": 0, "lines": (0..<lineCount).map(line), "items": items(), "round": 1, "warning": NSNull(), "error": NSNull(), "notice": NSNull()] as [String: Any], nil)
    case "get_meeting_status": replyHandler(status(), nil)
    case "painted": emit("painted_ms \(b["ms"]!)"); replyHandler(nil, nil)
    default: replyHandler(nil, nil)
    }
  }
  func applicationDidFinishLaunching(_ n: Notification) {
    let cfg = WKWebViewConfiguration()
    cfg.setURLSchemeHandler(self, forURLScheme: "app")
    cfg.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "ipc")
    let mock = """
      (() => { const cbs = {}; let n = 0; const ls = {};
        const post = (cmd, extra) => webkit.messageHandlers.ipc.postMessage({cmd, ...extra});
        window.__TAURI_INTERNALS__ = { metadata: {currentWindow: {label: 'meeting'}, currentWebview: {label: 'meeting'}},
          transformCallback: (f) => { cbs[++n] = f; return n; }, unregisterCallback: () => {},
          invoke: (cmd, args) => { if (cmd === 'plugin:event|listen') { ls[args.event] = args.handler; return Promise.resolve(args.handler); }
            return post(cmd, {}); } };
        window.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener: () => {} };
        window.__emit = (event, payload) => { const t = performance.now(); cbs[ls[event]]({event, id: 1, payload});
          requestAnimationFrame(() => { const c = new MessageChannel(); c.port1.onmessage = () => post('painted', {ms: performance.now() - t}); c.port2.postMessage(0); }); };
        const poll = \(poll); if (poll) { const si = window.setInterval.bind(window); window.setInterval = (f, ms) => si(f, ms === 200 ? poll : ms); }
      })();
      """
    cfg.userContentController.addUserScript(WKUserScript(source: mock, injectionTime: .atDocumentStart, forMainFrameOnly: true))
    let s = NSScreen.main!.visibleFrame
    window = NSWindow(contentRect: NSRect(x: s.maxX - 790, y: s.minY + 10, width: 780, height: 640), styleMask: [.titled], backing: .buffered, defer: false)
    window.title = "meeting-profile (measuring, closes itself)"
    window.level = .floating; window.ignoresMouseEvents = true
    web = WKWebView(frame: window.contentView!.bounds, configuration: cfg)
    web.autoresizingMask = [.width, .height]
    window.contentView!.addSubview(web); window.orderFrontRegardless()
    web.load(URLRequest(url: URL(string: "app://localhost/meeting.html")!))
    DispatchQueue.main.asyncAfter(deadline: .now() + 4) { self.measure() }
  }
  func measure() {
    let pid = { (k: String) in (self.web.value(forKey: k) as? NSNumber)?.intValue ?? 0 }
    web.evaluateJavaScript("[document.querySelectorAll('section:first-of-type .items-start').length, document.visibilityState].join(' ')") { r, _ in
      emit("dom \(r ?? "?") visible=\(self.window.occlusionState.contains(.visible))")
      emit("pids \(getpid()) \(pid("_webProcessIdentifier")) \(pid("_gpuProcessIdentifier"))")
    }
    if every > 0 {
      var i = lineCount
      Timer.scheduledTimer(withTimeInterval: every, repeats: true) { _ in
        var l = line(i); l["memo_id"] = 1; i += 1
        let j = String(data: try! JSONSerialization.data(withJSONObject: l), encoding: .utf8)!
        self.web.evaluateJavaScript("window.__emit('meeting-line', \(j)); 0")
      }
    }
    if let path = ProcessInfo.processInfo.environment["SNAP"] {
      DispatchQueue.main.asyncAfter(deadline: .now() + secs / 2) {
        self.web.takeSnapshot(with: nil) { image, _ in
          let png = image?.tiffRepresentation.flatMap(NSBitmapImageRep.init(data:))?.representation(using: .png, properties: [:])
          try? png?.write(to: URL(fileURLWithPath: path))
        }
      }
    }
    DispatchQueue.main.asyncAfter(deadline: .now() + secs) { emit("end"); NSApp.terminate(nil) }
  }
}
let app = NSApplication.shared, host = Host()
app.setActivationPolicy(.accessory); app.delegate = host; app.run()
