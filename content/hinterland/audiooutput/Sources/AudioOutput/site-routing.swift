import Darwin
import Foundation

struct SiteRule: Codable, Identifiable, Equatable {
    var id: String
    var name: String
    var outputUID: String
    var outputName: String
    var volume: Double? = nil
    var gain: Double { min(3, max(0, volume ?? 1)) }
}

struct SiteConfiguration: Codable {
    var enabled: Bool
    var sites: [SiteRule]
    var heartbeat: Date?
}

struct SiteStatus: Codable {
    var host: String
    var state: String
    var detail: String
    var outputUID: String
    var updatedAt: Date
}

enum SiteRouting {
    static let directory = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/AudioOutput", isDirectory: true)
    static let configurationURL = directory.appendingPathComponent("sites.json")

    static func load() -> SiteConfiguration {
        guard let data = try? Data(contentsOf: configurationURL),
              let configuration = try? JSONDecoder().decode(SiteConfiguration.self, from: data) else {
            return SiteConfiguration(enabled: true, sites: [SiteRule(
                id: "music.youtube.com", name: "YouTube Music", outputUID: "", outputName: "Normal output")])
        }
        return configuration
    }

    // Both the menu-bar app and native messaging hosts edit sites. Lock a stable
    // sibling because each atomic write replaces the configuration's inode.
    static func update(
        enabled: Bool? = nil, _ edit: (inout [SiteRule]) throws -> Void = { _ in }
    ) throws -> SiteConfiguration {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let lockPath = directory.appendingPathComponent("sites.lock").path
        let lock = open(lockPath, O_CREAT | O_RDWR | O_EXLOCK | O_CLOEXEC, 0o600)
        guard lock >= 0 else { throw AudioFailure(message: "Cannot lock site settings.") }
        defer { close(lock) }
        var configuration = snapshot()
        if let enabled {
            configuration.enabled = enabled
            configuration.heartbeat = Date()
        }
        try edit(&configuration.sites)
        try JSONEncoder().encode(configuration).write(to: configurationURL, options: .atomic)
        return configuration
    }

    static func snapshot() -> SiteConfiguration {
        var configuration = load()
        guard configuration.enabled else { return configuration }
        // Preserve a legacy desktop heartbeat before a popup edit replaces the file.
        if configuration.heartbeat == nil {
            let attributes = try? FileManager.default.attributesOfItem(atPath: configurationURL.path)
            configuration.heartbeat = attributes?[.modificationDate] as? Date
        }
        if Date().timeIntervalSince(configuration.heartbeat ?? .distantPast) > 10 {
            configuration.enabled = false
        }
        return configuration
    }

    static func status(_ host: String) -> SiteStatus? {
        guard validHost(host),
              let data = try? Data(contentsOf: directory.appendingPathComponent("status-\(host).json")),
              let value = try? JSONDecoder().decode(SiteStatus.self, from: data),
              Date().timeIntervalSince(value.updatedAt) < 10 else { return nil }
        return value
    }

    static func report(_ status: SiteStatus) throws {
        guard validHost(status.host) else { throw AudioFailure(message: "Invalid site hostname") }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(status).write(to: directory.appendingPathComponent("status-\(status.host).json"), options: .atomic)
    }

    static func validHost(_ host: String) -> Bool {
        !host.isEmpty && host.count <= 253 && host.range(of: "^[a-z0-9]+([.-][a-z0-9]+)*$", options: .regularExpression) != nil
    }
}
