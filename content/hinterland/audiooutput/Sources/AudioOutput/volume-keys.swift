import AppKit
import ApplicationServices
import os

@MainActor
final class VolumeKeys {
    private var tap: MediaKeyTap?
    var handlesKeys: Bool {
        get { tap?.handlesKeys ?? false }
        set { tap?.handlesKeys = newValue }
    }
    var onKey: ((VolumeKey, Bool) -> Void)?
    var available: Bool { tap != nil }
    private(set) var trusted = false
    private(set) var issue: String?

    func start() {
        trusted = AXIsProcessTrusted()
        guard trusted else { stop(); issue = "Enable Audio Output in Device Control and Data Access (Accessibility)."; return }
        guard tap == nil else { return }
        tap = MediaKeyTap { [weak self] sender, key, fine in
            guard let self, self.tap === sender, sender.handlesKeys else { return }
            self.onKey?(key, fine)
        }
        issue = tap == nil ? "Accessibility is enabled, but macOS could not create the volume-key event tap." : nil
    }

    func requestAccess() {
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        let trusted = AXIsProcessTrustedWithOptions(options)
        // macOS can suppress repeated prompts. Always give the button a destination.
        if !trusted,
           let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
        start()
    }

    func stop() {
        tap?.stop()
        tap = nil
    }

    deinit { tap?.stop() }
}

// WindowServer waits for an active filter to return even when the event passes
// through. Keep AppKit UI work, device discovery and volume writes off this loop.
private final class MediaKeyTap {
    private struct State {
        var handlesKeys = false
        var stopped = false
        var loop: CFRunLoop?
    }
    private let state = OSAllocatedUnfairLock(initialState: State())
    private var port: CFMachPort?
    private let onKey: @MainActor (MediaKeyTap, VolumeKey, Bool) -> Void

    var handlesKeys: Bool {
        get { state.withLock { $0.handlesKeys } }
        set { state.withLock { $0.handlesKeys = newValue } }
    }

    init?(onKey: @escaping @MainActor (MediaKeyTap, VolumeKey, Bool) -> Void) {
        self.onKey = onKey
        let mask = CGEventMask(1) << NSEvent.EventType.systemDefined.rawValue
        guard let port = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap,
            options: .defaultTap, eventsOfInterest: mask, callback: { _, type, event, context in
                guard let context else { return Unmanaged.passUnretained(event) }
                let tap = Unmanaged<MediaKeyTap>.fromOpaque(context).takeUnretainedValue()
                return autoreleasepool { tap.filter(type, event) }
            }, userInfo: Unmanaged.passUnretained(self).toOpaque()),
            let source = CFMachPortCreateRunLoopSource(nil, port, 0) else { return nil }
        self.port = port
        // The worker retains the callback context until it stops servicing the port.
        let thread = Thread { [self] in
            let loop = CFRunLoopGetCurrent()!
            CFRunLoopAddSource(loop, source, .defaultMode)
            let run = state.withLock {
                guard !$0.stopped else { return false }
                $0.loop = loop
                return true
            }
            if run { CFRunLoopRun() }
            CFRunLoopRemoveSource(loop, source, .defaultMode)
        }
        thread.name = "Audio Output volume keys"
        thread.qualityOfService = .userInteractive
        thread.start()
    }

    private func filter(_ type: CGEventType, _ event: CGEvent) -> Unmanaged<CGEvent>? {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let port, CFMachPortIsValid(port) { CGEvent.tapEnable(tap: port, enable: true) }
            return Unmanaged.passUnretained(event)
        }
        guard handlesKeys, let keyEvent = NSEvent(cgEvent: event), keyEvent.subtype.rawValue == 8,
              [0, 1, 7].contains((keyEvent.data1 >> 16) & 0xffff) else {
            return Unmanaged.passUnretained(event)
        }
        if let key = VolumeKey.decode(subtype: 8, data: keyEvent.data1) {
            let fine = keyEvent.modifierFlags.contains([.shift, .option])
            DispatchQueue.main.async { self.onKey(self, key, fine) }
        }
        return nil
    }

    func stop() {
        let loop = state.withLock {
            $0.handlesKeys = false
            $0.stopped = true
            let loop = $0.loop
            $0.loop = nil
            return loop
        }
        if let port { CFMachPortInvalidate(port) }
        if let loop {
            // A queued stop also works if registration just beat teardown and
            // the thread has not entered CFRunLoopRun yet.
            CFRunLoopPerformBlock(loop, CFRunLoopMode.defaultMode.rawValue) {
                CFRunLoopStop(CFRunLoopGetCurrent())
            }
            CFRunLoopWakeUp(loop)
        }
    }
}
