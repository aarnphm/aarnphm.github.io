import CryptoKit
import Foundation

public struct GarminWorkoutCalendar: Sendable {
  public let files: [WorkoutImportFile]
  public let scheduledWorkoutCount: Int
  private static let scheduleFilename = "TETHER-SCHEDULE.fit"

  public static func validateImportFiles(_ files: [WorkoutImportFile]) throws {
    guard let schedule = files.last, schedule.name == scheduleFilename else {
      throw GarminConnectError.workoutCalendarMismatch
    }
    let workouts = try WorkoutFIT.scheduledWorkouts(in: schedule.data)
    let expected = try workoutReferences(in: workouts)
    var remaining = Dictionary(uniqueKeysWithValues: expected.map { ($0.id, $0.identity) })
    guard files.count == remaining.count + 1 else {
      throw GarminConnectError.workoutCalendarMismatch
    }
    for file in files.dropLast() {
      let identity = try WorkoutFIT.identity(in: file.data)
      guard let id = identity.serialNumber, remaining.removeValue(forKey: id) == identity,
        file.name == filename(for: id, data: file.data)
      else {
        throw GarminConnectError.workoutCalendarMismatch
      }
    }
  }

  static func verifyRegistration(_ deviceID: UInt64, in data: Data) throws {
    struct RegisteredDevice: Decodable {
      let unitId: UInt64?
    }
    guard let devices = try? JSONDecoder().decode([RegisteredDevice].self, from: data) else {
      throw GarminConnectError.malformedResponse
    }
    guard deviceID != 0, devices.contains(where: { $0.unitId == deviceID }) else {
      throw GarminConnectError.unregisteredWorkoutDevice
    }
  }

  static func prepare(
    schedule: Data, download: (UInt32) async throws -> Data
  ) async throws -> GarminWorkoutCalendar {
    let workouts = try WorkoutFIT.scheduledWorkouts(in: schedule)
    let expected = try workoutReferences(in: workouts)
    var files: [WorkoutImportFile] = []
    for (id, identity) in expected {
      let fit = try await download(id)
      guard try WorkoutFIT.identity(in: fit) == identity else {
        throw GarminConnectError.workoutCalendarMismatch
      }
      files.append(WorkoutImportFile(name: filename(for: id, data: fit), data: fit))
    }
    files.append(WorkoutImportFile(name: scheduleFilename, data: schedule))
    return GarminWorkoutCalendar(files: files, scheduledWorkoutCount: workouts.count)
  }

  private static func workoutReferences(in workouts: [WorkoutFIT.ScheduledWorkout]) throws
    -> [(id: UInt32, identity: WorkoutFIT.Identity)]
  {
    var identities: [UInt32: WorkoutFIT.Identity] = [:]
    var references: [(UInt32, WorkoutFIT.Identity)] = []
    for workout in workouts {
      let identity = workout.identity
      // Connect encodes the workout template ID in both FIT files' serial number fields.
      guard let id = identity.serialNumber, id > 0 else {
        throw GarminConnectError.workoutCalendarMismatch
      }
      if let previous = identities[id] {
        guard previous == identity else { throw GarminConnectError.workoutCalendarMismatch }
        continue
      }
      identities[id] = identity
      references.append((id, identity))
    }
    return references
  }

  private static func filename(for id: UInt32, data: Data) -> String {
    // Keep older workout versions available while a replacement schedule is being staged.
    let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    return "TETHER-\(id)-\(digest).fit"
  }
}
