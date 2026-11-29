import CryptoKit
import Darwin
import Foundation
import TetherCore

/// A reservation is durable before any file can appear on the watch. Recovery only
/// touches reserved temporary names and verifies ownership before replacing a final.
struct WorkoutStagingJournal {
  static let scheduleName = "TETHER-SCHEDULE.fit"

  struct Artifact: Codable {
    let byteCount: Int
    let sha256: String

    init(_ data: Data) {
      byteCount = data.count
      sha256 = Self.digest(data)
    }

    func matches(_ data: Data) -> Bool {
      byteCount == data.count && sha256 == Self.digest(data)
    }

    private static func digest(_ data: Data) -> String {
      SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
  }

  struct Pending: Codable {
    let upload: String
    let incoming: Artifact
    let backup: String?
    let previous: Artifact?
    var publishing = false
  }

  struct State: Codable {
    var publishedSchedule: Artifact?
    var pending: [String: Pending] = [:]
  }

  private let url: URL
  private(set) var state: State

  static func withLock<Result>(
    directory: URL, deviceID: UInt64, operation: () throws -> Result
  ) throws -> Result {
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    let lock = directory.appendingPathComponent("\(deviceID).lock")
    let descriptor = Darwin.open(lock.path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
    guard descriptor >= 0 else {
      throw Failure(description: "Could not open the private workout staging lock")
    }
    defer { close(descriptor) }
    guard flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
      throw Failure(description: "Another Tether process is staging this watch")
    }
    return try operation()
  }

  init(directory: URL, deviceID: UInt64) throws {
    url = directory.appendingPathComponent("\(deviceID).json")
    do {
      state = try JSONDecoder().decode(State.self, from: Data(contentsOf: url))
    } catch CocoaError.fileReadNoSuchFile {
      state = State()
    }
  }

  static func isTemporaryName(_ name: String) -> Bool {
    let normalized = name.lowercased()
    return normalized.hasPrefix("tether-") && normalized.hasSuffix(".tmp")
      && UUID(uuidString: String(normalized.dropFirst(7).dropLast(4))) != nil
  }

  private func save() throws {
    try JSONEncoder().encode(state).write(to: url, options: .atomic)
  }

  mutating func reserve(
    file: WorkoutImportFile, replacing previous: Artifact?, in folder: WorkoutImportFolder
  ) throws -> Pending {
    func temporaryName() -> String { "tether-\(UUID().uuidString.lowercased()).tmp" }
    let pending = Pending(
      upload: temporaryName(), incoming: Artifact(file.data),
      backup: previous.map { _ in temporaryName() }, previous: previous)
    let entries = try folder.entries()
    for name in [pending.upload, pending.backup].compactMap({ $0 }) {
      guard try folder.matching(name, in: entries) == nil else {
        throw Failure(description: "MTP staging filename already exists")
      }
    }
    // Kalam's upload replaces existing objects, so reserve a verified vacant name.
    state.pending[file.name] = pending
    try save()
    return pending
  }

  mutating func publish(_ file: WorkoutImportFile, in folder: WorkoutImportFolder, readback: URL)
    throws
  {
    guard var pending = state.pending[file.name] else {
      throw Failure(description: "Missing Tether staging reservation for \(file.name)")
    }
    let entries = try folder.entries()
    guard let upload = try folder.matching(pending.upload, in: entries) else {
      throw Failure(description: "Missing staged workout import \(file.name)")
    }
    let existing = try folder.matching(file.name, in: entries)
    if let existing {
      guard let previous = pending.previous, let name = pending.backup,
        try folder.matching(name, in: entries) == nil,
        try matches(existing, previous, in: folder, readback: readback)
      else {
        throw Failure(description: "Watch import filename changed during staging: \(file.name)")
      }
    }
    pending.publishing = true
    state.pending[file.name] = pending
    try save()

    if let existing, let backup = pending.backup {
      try folder.rename(existing, to: backup)
      guard try folder.matching(file.name, in: folder.entries()) == nil else {
        throw Failure(description: "Could not move the previous staged import \(file.name)")
      }
    }
    try folder.rename(upload, to: file.name)
    guard let final = try folder.matching(file.name, in: folder.entries()),
      try folder.readBytes(final, count: file.data.count, in: readback) == file.data
    else {
      throw Failure(description: "Watch readback did not verify GARMIN/NewFiles/\(file.name)")
    }
    try finish(file.name, pending: pending, in: folder, readback: readback)
  }

  mutating func recover(in folder: WorkoutImportFolder, readback: URL) throws {
    for (name, pending) in state.pending.sorted(by: { $0.key < $1.key }) {
      let entries = try folder.entries()
      let upload = try folder.matching(pending.upload, in: entries)
      let final = try folder.matching(name, in: entries)
      if pending.publishing, upload == nil, let final,
        try matches(final, pending.incoming, in: folder, readback: readback)
      {
        try finish(name, pending: pending, in: folder, readback: readback)
        continue
      }
      if let backup = try verifiedBackup(pending, in: folder, readback: readback) {
        guard final == nil, let previous = pending.previous else {
          throw Failure(description: "Cannot restore the prior Tether staging file at \(name)")
        }
        try folder.rename(backup, to: name)
        guard let restored = try folder.matching(name, in: folder.entries()),
          try matches(restored, previous, in: folder, readback: readback)
        else {
          throw Failure(description: "Could not verify the restored Tether staging file \(name)")
        }
      }
      if let upload { try folder.removeTemporary(upload) }
      state.pending.removeValue(forKey: name)
      try save()
    }
  }

  private mutating func finish(
    _ name: String, pending: Pending, in folder: WorkoutImportFolder, readback: URL
  ) throws {
    if name == Self.scheduleName {
      state.publishedSchedule = pending.incoming
      try save()
    }
    if let backup = try verifiedBackup(pending, in: folder, readback: readback) {
      try folder.removeTemporary(backup)
    }
    state.pending.removeValue(forKey: name)
    try save()
  }

  private func verifiedBackup(
    _ pending: Pending, in folder: WorkoutImportFolder, readback: URL
  ) throws -> Entry? {
    guard let name = pending.backup,
      let backup = try folder.matching(name, in: folder.entries())
    else { return nil }
    guard let previous = pending.previous,
      try matches(backup, previous, in: folder, readback: readback)
    else {
      throw Failure(description: "Conflicting temporary workout backup on the watch")
    }
    return backup
  }

  private func matches(
    _ entry: Entry, _ artifact: Artifact, in folder: WorkoutImportFolder, readback: URL
  ) throws -> Bool {
    try folder.readBytes(entry, count: artifact.byteCount, in: readback).map(artifact.matches)
      == true
  }
}
