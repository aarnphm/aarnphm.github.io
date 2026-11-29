import Foundation
import XCTest

@testable import TetherCore

final class WorkoutFITTests: XCTestCase {
  // Synthetic workouts and schedule encoded with Garmin's FIT SDK 21.222.0.
  private let bike =
    "DgLmUmAAAAAuRklUO/9AAAAAAAUBAoQCAoQDBIwEBIYAAQIAAQD+/3hWNBKriWdFBUEAABoA"
    + "AwgLBwQBAgYChAFUZW1wbyBCaWtlAAIBAEIAABsABf4ChAEBAgIEhgMBAgcBAgIAAACguw0AAgD1cA=="
  private let revisedBike =
    "DgLmUmAAAAAuRklUO/9AAAAAAAUBAoQCAoQDBIwEBIYAAQIAAQD+/3hWNBKsiWdFBUEAABoA"
    + "AwgLBwQBAgYChAFUZW1wbyBCaWtlAAIBAEIAABsABf4ChAEBAgIEhgMBAgcBAgIAAACguw0AAgBE3Q=="
  private let existingSchedule =
    "DgLmUlEAAAAuRklU+SdAAAAAAAUBAoQCAoQDBIwAAQIEBIYA/wAAAGMAAAAH0OxmRUEAABwA"
    + "BwAChAEChAIEjAMEhgUBAgQBAgYEhgEBAP7/eFY0EquJZ0UAAAB8a0Xd4g=="
  private let refreshedSchedule =
    "DgLmUlEAAAAuRklU+SdAAAAAAAUBAoQCAoQDBIwAAQIEBIYA/wAAAGMAAAAH4PpmRUEAABwA"
    + "BwAChAEChAIEjAMEhgUBAgQBAgYEhgEBAP7/eFY0EquJZ0UAAAB8a0WSfQ=="
  private let movedSchedule =
    "DgLmUlEAAAAuRklU+SdAAAAAAAUBAoQCAoQDBIwAAQIEBIYA/wAAAGMAAAAH4PpmRUEAABwA"
    + "BwAChAEChAIEjAMEhgUBAgQBAgYEhgEBAP7/eFY0EquJZ0UAAIDNbEXpqg=="

  func testGarminScheduleLinksTheUnmodifiedWorkoutAndDecodesItsCivilDay() throws {
    let source = try XCTUnwrap(Data(base64Encoded: bike))
    let identity = try WorkoutFIT.identity(in: source)
    XCTAssertEqual(identity.manufacturer, 1)
    XCTAssertEqual(identity.product, 65534)
    XCTAssertEqual(identity.serialNumber, 0x1234_5678)
    XCTAssertEqual(identity.timeCreated, 0x4567_89ab)

    let knownSchedule = try XCTUnwrap(Data(base64Encoded: existingSchedule))
    let rows = try WorkoutFIT.scheduledWorkouts(in: knownSchedule)
    XCTAssertEqual(rows.count, 1)
    let row = try XCTUnwrap(rows.first)
    XCTAssertEqual(row.identity, identity)
    XCTAssertEqual(row.scheduledTime, 1_164_672_000)
    XCTAssertNoThrow(try WorkoutFIT.validateImport(source))
    XCTAssertNoThrow(try WorkoutFIT.validateImport(knownSchedule))
  }

  func testWorkoutIdentityIncludesCreationTime() throws {
    let original = try WorkoutFIT.identity(in: XCTUnwrap(Data(base64Encoded: bike)))
    let revised = try WorkoutFIT.identity(in: XCTUnwrap(Data(base64Encoded: revisedBike)))
    XCTAssertEqual(original.serialNumber, revised.serialNumber)
    XCTAssertNotEqual(original, revised)
  }

  func testScheduleComparisonIgnoresExportTimeAndDetectsWorkoutEdits() throws {
    let original = try XCTUnwrap(Data(base64Encoded: existingSchedule))
    let refreshed = try XCTUnwrap(Data(base64Encoded: refreshedSchedule))
    let moved = try XCTUnwrap(Data(base64Encoded: movedSchedule))
    XCTAssertTrue(try WorkoutFIT.equivalentSchedules(original, refreshed))
    XCTAssertFalse(try WorkoutFIT.equivalentSchedules(original, moved))
    XCTAssertThrowsError(try WorkoutFIT.equivalentSchedules(original, original.dropLast()))
  }

  func testEmptySchedulesAreValidAndCourseSchedulesCannotBeImported() throws {
    let empty = try XCTUnwrap(
      Data(
        base64Encoded:
          "DgLmUiMAAAAuRklUf9pAAAAAAAUBAoQCAoQDBIwAAQIEBIYA/wAAAGMAAAAH0OxmRRuE"))
    let course = try XCTUnwrap(
      Data(
        base64Encoded:
          "DgLmUlEAAAAuRklU+SdAAAAAAAUBAoQCAoQDBIwAAQIEBIYA/wAAAGMAAAAH0OxmRUEAABwA"
          + "BwAChAEChAIEjAMEhgUBAgQBAgYEhgEBAP7/eFY0EquJZ0UBAAB8a0XcMw=="))
    XCTAssertNoThrow(try WorkoutFIT.validateImport(empty))
    XCTAssertTrue(try WorkoutFIT.scheduledWorkouts(in: empty).isEmpty)
    XCTAssertThrowsError(try WorkoutFIT.validateImport(course))
  }

  func testCorruptFilesCannotBecomeImports() throws {
    let source = try XCTUnwrap(Data(base64Encoded: bike))
    var corrupt = source
    corrupt[corrupt.count - 1] ^= 1
    XCTAssertThrowsError(try WorkoutFIT.validateImport(corrupt))
    XCTAssertThrowsError(try WorkoutFIT.validateImport(source.dropLast()))
    XCTAssertThrowsError(
      try WorkoutFIT.identity(in: XCTUnwrap(Data(base64Encoded: existingSchedule))))
    XCTAssertThrowsError(try WorkoutFIT.scheduledWorkouts(in: source))
  }
}
