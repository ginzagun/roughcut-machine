import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class RoughcutModel: ObservableObject {
    enum Mode: String, CaseIterable, Identifiable {
        case lengkap = "Lengkap"
        case ringan = "Roughcut saja"
        var id: String { rawValue }
        var hint: String {
            switch self {
            case .lengkap:
                return "Potong jeda + buang duplikat, filler/retake, blur, goyang & shot gagal + SRT + Shotlist."
            case .ringan:
                return "Potong jeda antar kalimat + duplikat/goyang/unpurpose + SRT/Shotlist (tanpa buang filler, retake, blur)."
            }
        }
    }

    enum Engine: String, CaseIterable, Identifiable {
        case mlx = "Whisper Lokal (Offline)"
        case gemini = "Gemini Transcribe 1 (Online)"
        case silence = "Cepat Tanpa Transkrip"
        var id: String { rawValue }
        var code: String {
            switch self {
            case .mlx: return "mlx"
            case .gemini: return "gemini"
            case .silence: return "silence"
            }
        }
    }

    enum Output: String, CaseIterable, Identifiable {
        case mp4SrtShotlist = "MP4 + SRT + Shotlist"
        case allWithFcpxml = "MP4 + SRT + Shotlist + DaVinci"
        case timelineSrtShotlist = "Timeline + SRT + Shotlist saja"
        var id: String { rawValue }
    }

    enum Codec: String, CaseIterable, Identifiable {
        case hevc = "Hemat Tajam (H.265)"
        case h264 = "Universal (H.264)"
        var id: String { rawValue }
        var code: String { self == .hevc ? "hevc" : "h264" }
    }

    enum Orientation: String, CaseIterable, Identifiable {
        case source = "Ikuti Asli"
        case horizontal = "Horizontal (16:9)"
        case vertical = "Vertikal (9:16)"
        case square = "Persegi (1:1)"
        var id: String { rawValue }
        var code: String {
            switch self {
            case .source: return "source"
            case .horizontal: return "horizontal"
            case .vertical: return "vertical"
            case .square: return "square"
            }
        }
    }

    enum Resolution: String, CaseIterable, Identifiable {
        case source = "Ikuti Asli"
        case k4 = "4K (2160p)"
        case p1080 = "1080p"
        case p720 = "720p"
        var id: String { rawValue }
        var code: String {
            switch self {
            case .source: return "source"
            case .k4: return "4k"
            case .p1080: return "1080p"
            case .p720: return "720p"
            }
        }
    }

    enum Fit: String, CaseIterable, Identifiable {
        case pad = "Utuh / Pad"
        case crop = "Penuhi Layar / Crop"
        var id: String { rawValue }
        var code: String { self == .crop ? "crop" : "pad" }
    }

    enum Language: String, CaseIterable, Identifiable {
        case id = "Indonesia"
        case auto = "Otomatis"
        case ar = "Arab"
        case idAr = "ID + Arab"
        case en = "Inggris"
        var id: String { rawValue }
        var code: String {
            switch self {
            case .id: return "id"
            case .auto: return "auto"
            case .ar: return "ar"
            case .idAr: return "id,ar"
            case .en: return "en"
            }
        }
    }

    private static let defaults = UserDefaults.standard

    @Published var inputs: [URL] = []
    @Published var mode: Mode = Mode(rawValue: UserDefaults.standard.string(forKey: "v2_mode") ?? "") ?? .lengkap {
        didSet { Self.defaults.set(mode.rawValue, forKey: "v2_mode") }
    }
    @Published var engine: Engine = Engine(rawValue: UserDefaults.standard.string(forKey: "v2_engine") ?? "") ?? .mlx {
        didSet { Self.defaults.set(engine.rawValue, forKey: "v2_engine") }
    }
    @Published var output: Output = Output(rawValue: UserDefaults.standard.string(forKey: "v2_output") ?? "") ?? .mp4SrtShotlist {
        didSet { Self.defaults.set(output.rawValue, forKey: "v2_output") }
    }
    @Published var codec: Codec = Codec(rawValue: UserDefaults.standard.string(forKey: "v2_codec") ?? "") ?? .hevc {
        didSet { Self.defaults.set(codec.rawValue, forKey: "v2_codec") }
    }
    @Published var orientation: Orientation = Orientation(rawValue: UserDefaults.standard.string(forKey: "v2_orientation") ?? "") ?? .source {
        didSet {
            Self.defaults.set(orientation.rawValue, forKey: "v2_orientation")
            if orientation == .vertical { loudnorm = true }
        }
    }
    @Published var resolution: Resolution = Resolution(rawValue: UserDefaults.standard.string(forKey: "v2_resolution") ?? "") ?? .source {
        didSet { Self.defaults.set(resolution.rawValue, forKey: "v2_resolution") }
    }
    @Published var fit: Fit = Fit(rawValue: UserDefaults.standard.string(forKey: "v2_fit") ?? "") ?? .pad {
        didSet { Self.defaults.set(fit.rawValue, forKey: "v2_fit") }
    }
    @Published var language: Language = Language(rawValue: UserDefaults.standard.string(forKey: "v2_language") ?? "") ?? .id {
        didSet { Self.defaults.set(language.rawValue, forKey: "v2_language") }
    }
    @Published var geminiApiKey: String = UserDefaults.standard.string(forKey: "v2_gemini_key") ?? "" {
        didSet { Self.defaults.set(geminiApiKey, forKey: "v2_gemini_key") }
    }
    @Published var diarize: Bool = UserDefaults.standard.object(forKey: "v2_diarize") as? Bool ?? true {
        didSet { Self.defaults.set(diarize, forKey: "v2_diarize") }
    }
    @Published var dedup: Bool = UserDefaults.standard.object(forKey: "v2_dedup") as? Bool ?? true {
        didSet { Self.defaults.set(dedup, forKey: "v2_dedup") }
    }
    @Published var dropUnpurpose: Bool = UserDefaults.standard.object(forKey: "v2_dropUnpurpose") as? Bool ?? true {
        didSet { Self.defaults.set(dropUnpurpose, forKey: "v2_dropUnpurpose") }
    }
    @Published var dropShaky: Bool = UserDefaults.standard.object(forKey: "v2_dropShaky") as? Bool ?? true {
        didSet { Self.defaults.set(dropShaky, forKey: "v2_dropShaky") }
    }
    @Published var aiCurate: Bool = UserDefaults.standard.bool(forKey: "v2_aiCurate") {
        didSet { Self.defaults.set(aiCurate, forKey: "v2_aiCurate") }
    }
    @Published var denoise: Bool = false
    @Published var loudnorm: Bool = false
    @Published var autoReveal: Bool = true
    @Published var isRunning: Bool = false
    @Published var isDropTargeted: Bool = false
    @Published var logText: String = "Seret folder rekaman atau file video ke kotak di atas, lalu klik Mulai Roughcut v2.\n"
    @Published var lastOutputDir: URL? = nil
    @Published var progress: Double = 0
    @Published var stage: String = "Menyiapkan…"
    @Published var startedAt: Date? = nil

    private var process: Process? = nil
    private var lineBuffer: String = ""

    private func consume(_ chunk: String, flush: Bool = false) {
        lineBuffer += chunk
        var lines = lineBuffer.components(separatedBy: "\n")
        let partial = lines.popLast() ?? ""
        lineBuffer = flush ? "" : partial
        if flush && !partial.isEmpty { lines.append(partial) }
        var out = ""
        for line in lines {
            if let r = line.range(of: "@progress ") {
                let rest = line[r.upperBound...]
                let parts = rest.split(separator: " ", maxSplits: 1)
                if let first = parts.first, let v = Double(first) {
                    progress = max(progress, min(1, v))
                    if parts.count > 1 { stage = String(parts[1]) }
                }
                continue
            }
            out += line + "\n"
        }
        if !out.isEmpty { logText += out }
    }

    func setInputs(_ urls: [URL]) {
        let clean = urls.map { $0.standardizedFileURL }
        if !clean.isEmpty { inputs = clean }
    }

    func pickInputs() {
        let panel = NSOpenPanel()
        panel.title = "Pilih Folder Rekaman atau File Video"
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK { setInputs(panel.urls) }
    }

    private func resolveBinary() -> String {
        if let env = ProcessInfo.processInfo.environment["ROUGHCUT_BIN"],
           FileManager.default.isExecutableFile(atPath: env) {
            return env
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            "\(home)/projects/roughcut-machine/.venv/bin/roughcut",
            "\(home)/.local/bin/roughcut",
            "/opt/homebrew/bin/roughcut",
            "/usr/local/bin/roughcut",
        ]
        for c in candidates where FileManager.default.isExecutableFile(atPath: c) {
            return c
        }
        return candidates[0]
    }

    private func computeExpectedOutDir() -> URL? {
        guard let first = inputs.first else { return nil }
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: first.path, isDirectory: &isDir), isDir.boolValue {
            return first.appendingPathComponent("roughcut")
        }
        return first.deletingLastPathComponent().appendingPathComponent("roughcut")
    }

    func start() {
        guard !inputs.isEmpty, !isRunning else { return }
        let bin = resolveBinary()
        guard FileManager.default.isExecutableFile(atPath: bin) else {
            logText = "Error: Binary roughcut tidak ditemukan di \(bin).\n"
            return
        }

        var args = inputs.map { $0.path }
        args += ["--engine", engine.code, "--lang", language.code]
        args += ["--codec", codec.code, "--orientation", orientation.code]
        args += ["--resolution", resolution.code, "--fit", fit.code]
        if mode == .ringan { args.append("--lite") }
        if !dedup { args.append("--no-dedup") }
        if !dropUnpurpose { args.append("--keep-unpurpose") }
        if !dropShaky { args.append("--keep-shaky") }
        if aiCurate { args.append("--ai-curate") }
        if engine == .gemini && !diarize { args.append("--no-diarize") }

        switch output {
        case .mp4SrtShotlist:
            args.append("--no-fcpxml")
        case .allWithFcpxml:
            break
        case .timelineSrtShotlist:
            args.append("--no-render")
        }
        if orientation == .vertical {
            args += ["--max-pause", "0.35"]
        }
        if mode == .lengkap {
            if denoise { args.append("--denoise") }
            if loudnorm && output != .timelineSrtShotlist { args.append("--loudnorm") }
        }

        isRunning = true
        lastOutputDir = nil
        progress = 0
        stage = "Menyiapkan…"
        startedAt = Date()
        lineBuffer = ""
        logText = "$ roughcut " + args.map { $0.contains(" ") ? "\"\($0)\"" : $0 }.joined(separator: " ") + "\n\n"
        let expectedDir = computeExpectedOutDir()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: bin)
        proc.arguments = args
        var env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let extraPath = "/opt/homebrew/bin:/usr/local/bin:\(home)/.local/bin"
        env["PATH"] = extraPath + ":" + (env["PATH"] ?? "/usr/bin:/bin")
        env["PYTHONUNBUFFERED"] = "1"
        let trimmedKey = geminiApiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedKey.isEmpty {
            env["GEMINI_API_KEY"] = trimmedKey
        }
        proc.environment = env

        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe

        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            let chunk = String(decoding: data, as: UTF8.self)
            Task { @MainActor in
                self?.consume(chunk)
            }
        }

        proc.terminationHandler = { [weak self] p in
            pipe.fileHandleForReading.readabilityHandler = nil
            let rem = pipe.fileHandleForReading.readDataToEndOfFile()
            let tail = String(decoding: rem, as: UTF8.self)
            Task { @MainActor in
                guard let self else { return }
                self.consume(tail, flush: true)
                self.isRunning = false
                self.process = nil
                if p.terminationStatus == 0 {
                    self.logText += "\n✓ Selesai!\n"
                    NSSound(named: NSSound.Name("Glass"))?.play()
                    if let outDir = expectedDir, FileManager.default.fileExists(atPath: outDir.path) {
                        self.lastOutputDir = outDir
                        if self.autoReveal {
                            NSWorkspace.shared.open(outDir)
                        }
                    }
                } else {
                    self.logText += "\n✗ Berhenti (kode \(p.terminationStatus)).\n"
                    NSSound(named: NSSound.Name("Basso"))?.play()
                }
            }
        }

        do {
            try proc.run()
            process = proc
        } catch {
            isRunning = false
            logText += "\nGagal menjalankan roughcut: \(error.localizedDescription)\n"
        }
    }

    func cancel() {
        process?.terminate()
    }
}

private func elapsed(since start: Date?, now: Date) -> String {
    guard let start else { return "0:00" }
    let s = max(0, Int(now.timeIntervalSince(start)))
    return String(format: "%d:%02d", s / 60, s % 60)
}

struct ContentView: View {
    @ObservedObject var model: RoughcutModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ZStack {
                RoundedRectangle(cornerRadius: 12)
                    .fill(model.isDropTargeted ? Color.accentColor.opacity(0.14) : Color(NSColor.controlBackgroundColor))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12)
                            .strokeBorder(
                                model.isDropTargeted ? Color.accentColor : Color.secondary.opacity(0.35),
                                style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])
                            )
                    )

                VStack(spacing: 7) {
                    Image(systemName: model.inputs.isEmpty ? "film.stack" : "checkmark.circle.fill")
                        .font(.system(size: 26))
                        .foregroundStyle(model.inputs.isEmpty ? .secondary : Color.accentColor)

                    if model.inputs.isEmpty {
                        Text("Seret Folder Shooting atau File Video ke Sini")
                            .font(.headline)
                        Text("Roughcut v2: MP4 Hemat Tajam + SRT + Shotlist Headless")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else if model.inputs.count == 1 {
                        Text(model.inputs[0].lastPathComponent)
                            .font(.headline)
                            .lineLimit(1)
                        Text(model.inputs[0].path)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    } else {
                        Text("\(model.inputs.count) item dipilih")
                            .font(.headline)
                        Text(model.inputs.map(\.lastPathComponent).joined(separator: ", "))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }

                    HStack(spacing: 10) {
                        Button("Pilih Folder / Video…") { model.pickInputs() }
                            .disabled(model.isRunning)
                        if !model.inputs.isEmpty && !model.isRunning {
                            Button("Bersihkan") { model.inputs = [] }
                                .buttonStyle(.borderless)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.top, 2)
                }
                .padding(12)
            }
            .frame(height: 120)
            .onDrop(of: [.fileURL], isTargeted: $model.isDropTargeted) { providers in
                Task {
                    var urls: [URL] = []
                    for p in providers {
                        if let item = try? await p.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil),
                           let data = item as? Data,
                           let url = URL(dataRepresentation: data, relativeTo: nil) {
                            urls.append(url)
                        }
                    }
                    if !urls.isEmpty { model.setInputs(urls) }
                }
                return true
            }

            VStack(alignment: .leading, spacing: 9) {
                HStack(spacing: 14) {
                    Picker("Proses:", selection: $model.mode) {
                        ForEach(RoughcutModel.Mode.allCases) { m in Text(m.rawValue).tag(m) }
                    }
                    .pickerStyle(.segmented)
                    Picker("Transkrip:", selection: $model.engine) {
                        ForEach(RoughcutModel.Engine.allCases) { e in Text(e.rawValue).tag(e) }
                    }
                }
                .disabled(model.isRunning)

                Text(model.mode.hint)
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if model.engine == .gemini {
                    HStack(spacing: 10) {
                        Text("Gemini Key:")
                            .font(.subheadline)
                        SecureField("Kosongkan jika GEMINI_API_KEY sudah di env / ~/.env", text: $model.geminiApiKey)
                            .textFieldStyle(.roundedBorder)
                        Toggle("Deteksi Pembicara", isOn: $model.diarize)
                            .font(.subheadline)
                    }
                    .disabled(model.isRunning)
                }

                HStack(spacing: 14) {
                    Picker("Output:", selection: $model.output) {
                        ForEach(RoughcutModel.Output.allCases) { o in Text(o.rawValue).tag(o) }
                    }
                    Picker("Codec:", selection: $model.codec) {
                        ForEach(RoughcutModel.Codec.allCases) { c in Text(c.rawValue).tag(c) }
                    }
                    Picker("Bahasa:", selection: $model.language) {
                        ForEach(RoughcutModel.Language.allCases) { l in Text(l.rawValue).tag(l) }
                    }
                }
                .disabled(model.isRunning)

                HStack(spacing: 14) {
                    Picker("Orientasi:", selection: $model.orientation) {
                        ForEach(RoughcutModel.Orientation.allCases) { o in Text(o.rawValue).tag(o) }
                    }
                    Picker("Ukuran:", selection: $model.resolution) {
                        ForEach(RoughcutModel.Resolution.allCases) { r in Text(r.rawValue).tag(r) }
                    }
                    Picker("Klip Campur:", selection: $model.fit) {
                        ForEach(RoughcutModel.Fit.allCases) { f in Text(f.rawValue).tag(f) }
                    }
                }
                .disabled(model.isRunning)

                HStack(spacing: 14) {
                    Toggle("Buang duplikat", isOn: $model.dedup)
                    Toggle("Buang shot polos/jari/silau", isOn: $model.dropUnpurpose)
                    Toggle("Buang goyang (≥3 dtk)", isOn: $model.dropShaky)
                }
                .font(.subheadline)
                .disabled(model.isRunning)

                HStack(spacing: 14) {
                    Toggle("Denoise (DeepFilterNet)", isOn: $model.denoise)
                        .disabled(model.isRunning || model.mode == .ringan)
                    Toggle("Normalisasi -14 LUFS", isOn: $model.loudnorm)
                        .disabled(model.isRunning || model.mode == .ringan || model.output == .timelineSrtShotlist)
                    Toggle("Kurasi AI MiniCPM-V", isOn: $model.aiCurate)
                        .disabled(model.isRunning)
                    Spacer()
                    Toggle("Buka folder", isOn: $model.autoReveal)
                }
                .font(.subheadline)
            }

            HStack(spacing: 10) {
                if model.isRunning {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(model.stage)
                                .font(.subheadline)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer()
                            TimelineView(.periodic(from: .now, by: 1)) { ctx in
                                Text("\(Int(model.progress * 100))% · \(elapsed(since: model.startedAt, now: ctx.date))")
                                    .font(.subheadline.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                        ProgressView(value: model.progress)
                            .progressViewStyle(.linear)
                    }
                    Button("Batalkan", role: .destructive) { model.cancel() }
                } else {
                    Button(action: { model.start() }) {
                        Label("Mulai Roughcut v2", systemImage: "scissors")
                            .frame(minWidth: 150)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(model.inputs.isEmpty)

                    if let outDir = model.lastOutputDir {
                        Button("Buka Folder Hasil") {
                            NSWorkspace.shared.open(outDir)
                        }
                        .controlSize(.large)
                    }
                    Spacer()
                }
            }

            ScrollViewReader { proxy in
                ScrollView {
                    Text(model.logText)
                        .font(.system(size: 11.5, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                        .padding(10)
                        .id("BOTTOM")
                }
                .background(Color(NSColor.textBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.secondary.opacity(0.25)))
                .onChange(of: model.logText) { _ in
                    proxy.scrollTo("BOTTOM", anchor: .bottom)
                }
            }
            .frame(minHeight: 140)
        }
        .padding(18)
        .frame(minWidth: 680, minHeight: 590)
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let model = RoughcutModel()
    var window: NSWindow!

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        let view = ContentView(model: model)
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 700, height: 640),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Roughcut Machine v2"
        window.center()
        window.contentView = NSHostingView(rootView: view)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func application(_ sender: NSApplication, open urls: [URL]) {
        model.setInputs(urls)
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct RoughcutMachineMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = MainActor.assumeIsolated { AppDelegate() }
        app.delegate = delegate
        app.run()
    }
}
