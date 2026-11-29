import Foundation
import TetherCore

func loadWorkoutImport(_ url: URL) throws -> [WorkoutImportFile] {
  let files = try JSONDecoder().decode([WorkoutImportFile].self, from: Data(contentsOf: url))
  try GarminWorkoutCalendar.validateImportFiles(files)
  return files
}

func stageWorkouts(
  _ files: [WorkoutImportFile], deviceID: UInt64, journalDirectory: URL, using transport: Kalam
) throws -> [WorkoutImportReceipt] {
  let folder = try WorkoutImportFolder(transport: transport)
  guard try folder.deviceID() == deviceID else {
    throw Failure(description: "Garmin unit ID changed before staging workouts")
  }
  let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
    "tether-workouts-\(UUID().uuidString)", isDirectory: true)
  try FileManager.default.createDirectory(
    at: scratch, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
  defer { try? FileManager.default.removeItem(at: scratch) }
  let readback = scratch.appendingPathComponent("readback", isDirectory: true)
  try FileManager.default.createDirectory(at: readback, withIntermediateDirectories: false)
  var journal = try WorkoutStagingJournal(directory: journalDirectory, deviceID: deviceID)
  try journal.recover(in: folder, readback: readback)

  let entries = try folder.entries()
  var alreadyStaged: Set<String> = []
  var replacements: [String: WorkoutStagingJournal.Artifact] = [:]
  for file in files {
    if let existing = try folder.matching(file.name, in: entries) {
      let isSchedule = file.name == WorkoutStagingJournal.scheduleName
      let owned = isSchedule ? journal.state.publishedSchedule : nil
      let readCount =
        owned.flatMap { Int64($0.byteCount) == existing.size ? $0.byteCount : nil }
        ?? file.data.count
      let staged = try folder.readBytes(existing, count: readCount, in: readback)
      if staged == file.data
        || (isSchedule
          && staged.map {
            (try? WorkoutFIT.equivalentSchedules($0, file.data)) == true
          } == true)
      {
        alreadyStaged.insert(file.name)
      } else if let owned, let staged, owned.matches(staged) {
        replacements[file.name] = owned
      } else {
        throw Failure(
          description: "The watch already has different bytes at \(file.name) in GARMIN/NewFiles. "
            + "Unplug the watch to let it process pending files, then reconnect and sync.")
      }
    }
  }

  // Keep incomplete objects outside the watch's FIT namespace until every upload reads back.
  for file in files where !alreadyStaged.contains(file.name) {
    let pending = try journal.reserve(
      file: file, replacing: replacements[file.name], in: folder)
    let local = scratch.appendingPathComponent(pending.upload)
    try file.data.write(to: local)
    try transport.uploadStagingFile(storage: folder.storage, source: local, folder: folder.path)
    guard let entry = try folder.matching(pending.upload, in: folder.entries()),
      try folder.readBytes(entry, count: file.data.count, in: readback) == file.data
    else {
      throw Failure(description: "Watch readback did not match staged bytes for \(file.name)")
    }
  }

  return try files.map { file in
    if !alreadyStaged.contains(file.name) {
      try journal.publish(file, in: folder, readback: readback)
    }
    return WorkoutImportReceipt(
      name: file.name, byteCount: file.data.count, alreadyStaged: alreadyStaged.contains(file.name))
  }
}

struct WorkoutImportFolder {
  let transport: Kalam
  let storage: UInt32
  let garminPath: String
  let path: String

  init(transport: Kalam) throws {
    var folders: [(UInt32, String, String)] = []
    for storage in try transport.storageList() {
      let root = try transport.entries(storage: storage.sid, path: "/")
      for garmin in root where garmin.isFolder && garmin.name.lowercased() == "garmin" {
        guard garmin.path == "/" + garmin.name else {
          throw Failure(description: "Invalid path for watch GARMIN folder")
        }
        let children = try transport.entries(storage: storage.sid, path: garmin.path)
        for folder in children where folder.isFolder && folder.name.lowercased() == "newfiles" {
          guard folder.path == garmin.path + "/" + folder.name else {
            throw Failure(description: "Invalid path for watch GARMIN/NewFiles folder")
          }
          folders.append((storage.sid, garmin.path, folder.path))
        }
      }
    }
    guard folders.count == 1, let folder = folders.first else {
      throw Failure(description: "The watch must expose exactly one GARMIN/NewFiles folder")
    }
    self.transport = transport
    (storage, garminPath, path) = folder
  }

  func deviceID() throws -> UInt64 {
    let files = try transport.entries(storage: storage, path: garminPath)
    let descriptions = files.filter { $0.name.lowercased() == "garmindevice.xml" }
    guard descriptions.count == 1, let description = descriptions.first, !description.isFolder,
      description.path == garminPath + "/" + description.name
    else {
      throw Failure(description: "The watch must expose a unique GarminDevice.xml")
    }
    let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
      "tether-device-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(
      at: scratch, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer { try? FileManager.default.removeItem(at: scratch) }
    try transport.copy(storage: storage, path: description.path, destination: scratch)
    let file = scratch.appendingPathComponent(description.name)
    let xml = try XMLDocument(data: Data(contentsOf: file), options: .nodeLoadExternalEntitiesNever)
    let devicePath = "/*[local-name()='Device']"
    let ids = try xml.nodes(forXPath: devicePath + "/*[local-name()='Id']")
    guard ids.count == 1, let text = ids.first?.stringValue,
      let id = UInt64(text.trimmingCharacters(in: .whitespacesAndNewlines)), id > 0
    else {
      throw Failure(description: "The watch did not report a valid Garmin unit ID")
    }

    let typePath = devicePath + "/*[local-name()='MassStorageMode']/*[local-name()='DataType']"
    for type in ["FIT_TYPE_5", "FIT_TYPE_7"] {
      let inputFilePath =
        typePath + "[*[local-name()='Name']='\(type)']"
        + "/*[local-name()='File'][*[local-name()='TransferDirection']='InputToUnit']"
      let locations = try xml.nodes(forXPath: inputFilePath + "/*[local-name()='Location']")
      let supported = try locations.contains { location in
        let path = try location.nodes(forXPath: "./*[local-name()='Path']").first?.stringValue
        let ext = try location.nodes(forXPath: "./*[local-name()='FileExtension']").first?
          .stringValue
        return path?.lowercased() == "garmin/newfiles" && ext?.lowercased() == "fit"
      }
      guard supported else {
        throw Failure(description: "The watch does not declare \(type) input in GARMIN/NewFiles")
      }
    }
    return id
  }

  func entries() throws -> [Entry] {
    try transport.entries(storage: storage, path: path)
  }

  func rename(_ entry: Entry, to name: String) throws {
    try transport.renameStagingFile(storage: storage, path: entry.path, to: name)
  }

  func removeTemporary(_ entry: Entry) throws {
    guard WorkoutStagingJournal.isTemporaryName(entry.name) else {
      throw Failure(description: "Refusing to remove a file outside Tether staging")
    }
    try transport.removeStagingFile(storage: storage, path: entry.path)
  }

  func matching(_ name: String, in entries: [Entry]) throws -> Entry? {
    let matches = entries.filter { $0.name.lowercased() == name.lowercased() }
    guard let entry = matches.first else { return nil }
    guard matches.count == 1, !entry.isFolder, entry.path == path + "/" + entry.name else {
      throw Failure(description: "Ambiguous watch import filename: \(name)")
    }
    return entry
  }

  func readBytes(_ entry: Entry, count: Int, in readback: URL) throws -> Data? {
    guard entry.size == count else { return nil }
    let copied = readback.appendingPathComponent(entry.name)
    defer { try? FileManager.default.removeItem(at: copied) }
    try transport.copy(storage: storage, path: entry.path, destination: readback)
    return try Data(contentsOf: copied)
  }
}
