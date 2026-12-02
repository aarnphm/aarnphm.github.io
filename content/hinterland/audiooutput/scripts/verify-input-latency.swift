// Compile with volume-keys.swift and master-level.swift. Run in a logged-in
// macOS session with event-tap access. No mouse or typing events are posted.
import AppKit

private let tag = Int64.random(in: 1...Int64.max)
private let systemEvent = CGEventType(rawValue: UInt32(NSEvent.EventType.systemDefined.rawValue))!
private let arrived = DispatchSemaphore(value: 0)

@main struct VerifyInputLatency {
    @MainActor static func main() {
        let keys = VolumeKeys()
        keys.start()
        guard keys.available else { fail("Volume-key tap unavailable") }
        keys.handlesKeys = true
        let ready = DispatchSemaphore(value: 0)
        let send = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)
        Thread.detachNewThread {
            // Observe downstream of the production session tap. Consume only
            // this probe's otherwise unused subtype before delivery to any app.
            guard let observer = CGEvent.tapCreate(tap: .cgAnnotatedSessionEventTap,
                place: .tailAppendEventTap, options: .defaultTap,
                eventsOfInterest: CGEventMask(1) << systemEvent.rawValue,
                callback: { _, _, event, _ in
                    guard event.getIntegerValueField(.eventSourceUserData) == tag else {
                        return Unmanaged.passUnretained(event)
                    }
                    arrived.signal()
                    CFRunLoopStop(CFRunLoopGetCurrent())
                    return nil
                }, userInfo: nil),
                let source = CFMachPortCreateRunLoopSource(nil, observer, 0),
                let event = NSEvent.otherEvent(with: .systemDefined, location: .zero,
                    modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                    windowNumber: 0, context: nil, subtype: Int16.max, data1: 0, data2: 0)?.cgEvent
            else { fail("Downstream probe unavailable") }
            CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .defaultMode)
            event.setIntegerValueField(.eventSourceUserData, value: tag)
            ready.signal()
            send.wait()
            event.post(tap: .cghidEventTap)
            CFRunLoopRunInMode(.defaultMode, 2, false)
            CFMachPortInvalidate(observer)
            finished.signal()
        }
        guard ready.wait(timeout: .now() + 4) == .success else { fail("Probe did not start") }
        let start = DispatchTime.now()
        send.signal()
        // A synchronous device scan occupies this same main thread in the app.
        let independent = arrived.wait(timeout: .now() + .milliseconds(250)) == .success
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
        // If blocked, let the baseline deliver the event before reporting failure.
        let deadline = Date().addingTimeInterval(2)
        while finished.wait(timeout: .now()) != .success {
            guard Date() < deadline else { fail("Probe event never arrived") }
            RunLoop.current.run(until: Date().addingTimeInterval(0.005))
        }
        keys.stop()
        if !independent {
            guard arrived.wait(timeout: .now()) == .success else { fail("Probe event never arrived") }
            fail("System event waited for the main thread (250 ms)")
        }
        print(String(format: "PASS: downstream delivery in %.2f ms with main thread occupied", ms))
    }

    private static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data(("\(message)\n").utf8))
        exit(1)
    }
}
