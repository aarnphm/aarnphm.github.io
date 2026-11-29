import Foundation

public enum WorkoutFIT {
  public struct Identity: Hashable, Sendable {
    public let manufacturer: UInt16?
    public let product: UInt16?
    public let serialNumber: UInt32?
    public let timeCreated: UInt32?

    fileprivate init(_ message: FITInspector.Message, firstField: UInt8) {
      let manufacturer: UInt16? = message.value(firstField)
      let product: UInt16? = message.value(firstField + 1)
      let serialNumber: UInt32? = message.value(firstField + 2)
      let timeCreated: UInt32? = message.value(firstField + 3)
      self.manufacturer = manufacturer == .max ? nil : manufacturer
      self.product = product == .max ? nil : product
      self.serialNumber = serialNumber == 0 ? nil : serialNumber
      self.timeCreated = timeCreated == .max ? nil : timeCreated
    }
  }

  public struct ScheduledWorkout: Hashable, Sendable {
    public let identity: Identity
    /// Seconds since midnight on 1989-12-31 in the workout's local calendar.
    public let scheduledTime: UInt32
  }

  public static func validateImport(_ data: Data) throws {
    _ = try inspect([UInt8](data))
  }

  public static func identity(in data: Data) throws -> Identity {
    guard case .workout(let identity) = try inspect([UInt8](data)) else {
      throw ImportError.fileType
    }
    return identity
  }

  public static func scheduledWorkouts(in data: Data) throws -> [ScheduledWorkout] {
    guard case .schedule(let workouts, _) = try inspect([UInt8](data)) else {
      throw ImportError.fileType
    }
    return workouts
  }

  public static func equivalentSchedules(_ lhs: Data, _ rhs: Data) throws -> Bool {
    try comparableSchedule(lhs) == comparableSchedule(rhs)
  }

  private static func comparableSchedule(_ data: Data) throws -> ArraySlice<UInt8> {
    var bytes = [UInt8](data)
    guard case .schedule(_, let creationTime) = try inspect(bytes) else {
      throw ImportError.fileType
    }
    // Connect regenerates the file creation timestamp and the file CRC on export.
    if let creationTime {
      bytes.replaceSubrange(creationTime, with: [0, 0, 0, 0])
    }
    return bytes.dropLast(2)
  }

  private enum Contents {
    case workout(Identity)
    case schedule([ScheduledWorkout], creationTime: Range<Int>?)
  }

  private enum FileType: UInt8 {
    case workout = 5
    case schedule = 7
  }

  private static func inspect(_ bytes: [UInt8]) throws -> Contents {
    var fileType: FileType?
    var identity: Identity?
    var scheduleCreationTime: Range<Int>?
    var workoutStepCount: UInt16?
    var steps: Set<UInt16> = []
    var schedule: [ScheduledWorkout] = []

    try FITInspector.visitSegment(bytes, selecting: [0, 26, 27, 28]) { message in
      switch message.number {
      case 0:  // file_id
        guard fileType == nil, let raw: UInt8 = message.value(0),
          let type = FileType(rawValue: raw)
        else { throw ImportError.fileType }
        fileType = type
        if type == .workout {
          identity = Identity(message, firstField: 1)
        } else {
          scheduleCreationTime = message.fieldRange(4, size: 4)
        }
      case 26:  // workout
        guard fileType == .workout, workoutStepCount == nil,
          let count: UInt16 = message.value(6), count > 0, count != .max
        else { throw ImportError.workout }
        workoutStepCount = count
      case 27:  // workout_step
        guard let count = workoutStepCount, let index: UInt16 = message.value(254),
          index < count, steps.insert(index).inserted
        else { throw ImportError.workout }
      case 28:  // schedule
        guard fileType == .schedule, let type: UInt8 = message.value(5), type <= 1,
          let time: UInt32 = message.value(6), time != .max
        else { throw ImportError.schedule }
        guard type == 0 else { throw ImportError.scheduledCourse }
        schedule.append(
          ScheduledWorkout(
            identity: Identity(message, firstField: 0), scheduledTime: time))
      default:
        break
      }
    }

    switch fileType {
    case .workout:
      guard let identity, let count = workoutStepCount, steps.count == Int(count) else {
        throw ImportError.workout
      }
      return .workout(identity)
    case .schedule:
      return .schedule(schedule, creationTime: scheduleCreationTime)
    case nil:
      throw ImportError.fileType
    }
  }

  public enum ImportError: LocalizedError {
    case fileType, workout, schedule, scheduledCourse

    public var errorDescription: String? {
      switch self {
      case .fileType: return "Expected a single workout or schedule FIT file."
      case .workout: return "The workout FIT file has missing or invalid steps."
      case .schedule: return "The schedule FIT file contains an invalid calendar entry."
      case .scheduledCourse:
        return "The workout calendar includes a course that Tether cannot sync."
      }
    }
  }
}
