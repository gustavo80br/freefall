import Foundation
import FreefallClient
import FreefallCore
import SwiftUI

/// The on-device speech models: asks the brain's `speech-model` command to
/// check, download or remove them, one at a time, and follows its output.
/// The states live in `SpeechInstall` (FreefallCore), which is tested.
/// Used by Settings > Voice and by the Voice step of onboarding.
final class SpeechModels: ObservableObject {
    @Published private(set) var flow = SpeechInstall()
    @Published var available = true
    @Published var needsRuntime = false  // this brain has no local-stt extra: nothing to download into
    @Published private(set) var removing: String?  // the model being removed
    @Published private(set) var removalErrors: [String: String] = [:]  // why the last remove failed, by model
    private var process: Process?
    /// The brain's command line for `speech-model ...`; a fake tool in tests.
    var tool: ([String]) throws -> (executable: String, arguments: [String]) = {
        let c = try BrainProcess.tool($0)
        return (c.executable, c.arguments)
    }

    init(preview: SpeechInstall? = nil) {
        if let preview { flow = preview }
    }

    func state(_ id: String) -> SpeechModelState { flow.state(id) }
    /// The model being downloaded or removed.
    var working: String? { flow.working ?? removing }

    func refresh() {
        needsRuntime = false
        run(["status"]) { [weak self] line in
            if line == "unavailable" { self?.available = false }
            if line == "needs-runtime" { self?.needsRuntime = true }
            if LocalSpeechModel.status(line: line) != nil { self?.available = true; self?.flow.status(line: line) }
        } end: { _ in }
    }

    /// Downloads one model (only when the user picked it); `done` gets it once ready.
    func install(_ id: String, then done: @escaping () -> Void) {
        guard process == nil, flow.begin(id) else { return }
        removalErrors[id] = nil
        run(["install", id]) { [weak self] line in
            self?.flow.install(line: line)
        } end: { [weak self] _ in
            if self?.flow.ended() == id { done() }
        }
    }

    func remove(_ id: String) {
        guard process == nil, working == nil else { return }
        removing = id
        removalErrors[id] = nil
        var output: [String] = []
        run(["remove", id]) { output.append($0) } end: { [weak self] ok in
            self?.removing = nil
            if let why = SpeechModelState.removalError(succeeded: ok, output: output) {
                // Files may remain: show why, and re-read what is really on disk.
                self?.removalErrors[id] = why
                self?.refresh()
            } else {
                self?.flow.removed(id)
            }
        }
    }

    func cancel() {
        process?.terminate()
        process = nil
        removing = nil
        flow.cancel()
    }

    /// Runs the tool off the main thread; `line` and `end` come on it, and
    /// not at all once cancelled.
    private func run(_ action: [String], line: @escaping (String) -> Void, end: @escaping (Bool) -> Void) {
        guard process == nil else { return }
        guard let cmd = try? tool(["speech-model"] + action) else {
            available = false
            return end(false)
        }
        let p = Process(), out = Pipe()
        p.executableURL = URL(fileURLWithPath: cmd.executable)
        p.arguments = cmd.arguments
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        p.standardInput = FileHandle.nullDevice
        process = p
        func onMain(_ f: @escaping () -> Void) {
            DispatchQueue.main.async { [weak self] in if self?.process === p { f() } }
        }
        DispatchQueue.global().async {
            var ok = false
            if (try? p.run()) != nil {
                var buffer = Data()
                while case let d = out.fileHandleForReading.availableData, !d.isEmpty {
                    buffer.append(d)
                    while let nl = buffer.firstIndex(of: 10) {
                        let text = String(decoding: buffer[..<nl], as: UTF8.self)
                        buffer.removeSubrange(...nl)
                        onMain { line(text) }
                    }
                }
                p.waitUntilExit()
                ok = p.terminationStatus == 0
            }
            onMain { [weak self] in
                self?.process = nil
                end(ok)
            }
        }
    }
}

/// Settings > Voice: who turns speech into text.
struct SpeechRecognitionSection: View {
    @ObservedObject var state: AppState
    @StateObject private var models = SpeechModels()

    var body: some View {
        Section(header: FormHeader("Speech recognition")) {
            Picker("Understand speech with", selection: $state.speechModel) {
                Text(serviceLabel).tag("")
                ForEach(LocalSpeechModel.all.filter { models.state($0.id) == .ready || $0.id == state.speechModel }) {
                    Text($0.name + " (on this Mac)").tag($0.id)
                }
            }
            Text(note).font(T.callout).foregroundStyle(P.ink2)
            if !state.autoStartBrain {
                Text("This app is connected to a separately started brain. Change its --stt option or config file and restart that brain to change speech recognition. The choices below inspect this app's local Python installation, not the connected brain.")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
        }
        .onAppear { models.refresh() }
        Section(header: FormHeader("Models on this Mac")) {
            if models.available {
                if models.needsRuntime {
                    Text("The local Python installation has no speech runtime. In a separate Python 3.12 or 3.13 environment, install Freefall's [local-stt] extra, then download a model below. This does not require a cloud API key.")
                        .font(T.callout).foregroundStyle(P.ink2)
                }
                ForEach(LocalSpeechModel.all) { row($0) }
            } else {
                Text("No downloadable speech models are available with this Python installation. They require Python 3.12 or 3.13 and Freefall's [local-stt] extra. Create a separate environment; you do not need to delete the current one. Alternatively, configure a local Whisper server with Voice stays on this Mac.")
                    .font(T.callout).foregroundStyle(P.ink2)
            }
        }
    }

    func row(_ m: LocalSpeechModel) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Text(m.name)
                Text(m.size).font(T.caption).foregroundStyle(P.ink3)
                Spacer()
                switch models.state(m.id) {
                case .checking, .unavailable: ProgressView().controlSize(.small)
                case .missing, .failed:
                    Button("Download") { models.install(m.id) { state.speechModel = m.id } }
                        .disabled(models.working != nil || models.needsRuntime)
                case .downloading(let p):
                    ProgressView(value: p).frame(width: 110)
                    Text("\(Int(p * 100)) %").font(T.mono.monospacedDigit()).foregroundStyle(P.ink2)
                    Button("Cancel") { models.cancel() }
                case .ready:
                    if state.speechModel == m.id { Text("In use").font(T.caption).foregroundStyle(P.landed) }
                    Button("Remove") {
                        if state.speechModel == m.id { state.speechModel = "" }
                        models.remove(m.id)
                    }
                    .disabled(models.working != nil)
                }
            }
            Text(m.note).font(T.callout).foregroundStyle(P.ink2)
            if case .failed(let why) = models.state(m.id) { Text(why).font(T.callout).foregroundStyle(.red) }
            if let why = models.removalErrors[m.id] { Text(why).font(T.callout).foregroundStyle(.red) }
        }
    }

    var serviceLabel: String {
        state.brainReportsVoiceLocal == true || state.voiceLocal ? "Configured local service" : "Cloud / configured service"
    }

    var note: String {
        if state.brainReportsVoiceLocal == true {
            return "The connected brain is configured for local speech recognition. This reports its configuration, not readiness: a local Whisper server must be running, or its on-device speech model must be installed. Copilot handles the text after transcription, not the microphone audio."
        }
        if !state.autoStartBrain {
            return "Speech recognition is controlled by the external brain. This selector alone does not tell you where it sends audio; check that brain's --stt option or config."
        }
        if !state.speechModel.isEmpty {
            return "Used for the talk keys. Your voice stays on this Mac; the text of what you say still goes to your model. Live mode stays off while a model here is in use, because it streams your voice to its model."
        }
        if state.voiceLocal {
            return "Uses a Whisper server on 127.0.0.1:8178. Turning this on does not install or start that server. No audio is sent to a cloud service by this speech setting."
        }
        return "Uses the brain's configured speech service, which may need its own API key. Copilot is a text/image model, not speech to text. Download a model below to transcribe on this Mac instead."
    }
}
