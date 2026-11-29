import Security
import XCTest

@testable import TetherCore

final class GarminManagedSessionTests: XCTestCase {
  private let now = Date(timeIntervalSince1970: 1_700_000_000)

  func testExpiredImportPicksUpNewerAccessTokenForSameAccount() throws {
    try withSource { source, file in
      let anchor = credential(account: "person-a", issued: -120, expires: -30)
      let refreshed = credential(account: "person-a", issued: -10, expires: 600)
      try Self.write(refreshed, to: file)
      XCTAssertEqual(source.replacement(for: anchor, at: now)?.token, refreshed.token)

      let another = credential(account: "person-b", issued: -5, expires: 900)
      try Self.write(another, to: file)
      XCTAssertNil(source.replacement(for: anchor, at: now))
    }
  }

  func testManagedSourceWillNotSupplyOlderOrRejectedCredentials() throws {
    try withSource { source, file in
      let anchor = credential(account: "person-a", issued: -120, expires: -30)
      try Self.write(credential(account: "person-a", issued: -180, expires: 300), to: file)
      XCTAssertNil(source.replacement(for: anchor, at: now))
      let rejected = credential(account: "person-a", issued: -10, expires: 300)
      try Self.write(rejected, to: file)
      XCTAssertNil(source.replacement(for: anchor, excluding: [rejected.token], at: now))
    }
  }

  func testManagedSourceRejectsNonprivateAndNonregularFiles() throws {
    try withSource { source, file in
      let anchor = credential(account: "person-a", issued: -120, expires: -30)
      let refreshed = credential(account: "person-a", issued: -10, expires: 600)
      try Self.write(refreshed, to: file, mode: 0o644)
      XCTAssertNil(source.replacement(for: anchor, at: now))
      try FileManager.default.removeItem(at: file)
      let target = file.deletingLastPathComponent().appendingPathComponent("alternate.json")
      try Self.write(refreshed, to: target)
      try FileManager.default.createSymbolicLink(at: file, withDestinationURL: target)
      XCTAssertNil(source.replacement(for: anchor, at: now))
    }
  }

  func testRunningClientPicksUpOwnerRefreshAfterStoredTokenExpires() async throws {
    let directory = try privateDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("garmin_tokens.json")
    let anchor = credential(account: "person-a", issued: -120, expires: -30, now: .now)
    let client = GarminConnectClient(managedSession: GarminManagedSession(url: file)) { _ in anchor
    }
    let expired = await client.hasSession()
    XCTAssertFalse(expired)
    try Self.write(credential(account: "another", issued: -15, expires: 900, now: .now), to: file)
    let wrongAccount = await client.hasSession()
    XCTAssertFalse(wrongAccount)
    try Self.write(credential(account: "person-a", issued: -10, expires: 600, now: .now), to: file)
    let refreshed = await client.hasSession()
    XCTAssertTrue(refreshed)
    try FileManager.default.removeItem(at: file)
    let availableDuringRefresh = await client.hasSession()
    XCTAssertTrue(availableDuringRefresh)
  }

  func testRejectedReadRecoversWhenOwnerRefreshesDuringRequest() async throws {
    for status in [401, 403] {
      let directory = try privateDirectory()
      defer { try? FileManager.default.removeItem(at: directory) }
      let file = directory.appendingPathComponent("garmin_tokens.json")
      let anchor = credential(account: "person-a", issued: -120, expires: 600, now: .now)
      let refreshed = credential(account: "person-a", issued: -10, expires: 900, now: .now)
      let client = GarminConnectClient(
        managedSession: GarminManagedSession(url: file),
        requestData: { request in
          if request.value(forHTTPHeaderField: "Authorization") == "Bearer \(anchor.token)" {
            try Self.write(refreshed, to: file)
            return try Self.response(request, status: status)
          }
          return try Self.response(request, status: 200, body: #"{"activityId":42}"#)
        },
        readStoredCredential: { _ in anchor })
      try await client.verify(activityID: "42")
    }
  }

  func testResourceForbiddenDoesNotInvalidateTheCurrentSession() async throws {
    let directory = try privateDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("garmin_tokens.json")
    let anchor = credential(account: "person-a", issued: -120, expires: 600, now: .now)
    actor LockedAfterInitialRead {
      let anchor: GarminAccessCredential
      var available = true
      init(_ anchor: GarminAccessCredential) { self.anchor = anchor }
      func read() throws -> GarminAccessCredential {
        guard available else {
          throw GarminConnectError.credentialStorage(errSecInteractionNotAllowed)
        }
        available = false
        return anchor
      }
    }
    let keychain = LockedAfterInitialRead(anchor)
    let client = GarminConnectClient(
      managedSession: GarminManagedSession(url: file),
      requestData: { request in
        if request.url?.lastPathComponent == "42" {
          return try Self.response(request, status: 403)
        }
        return try Self.response(request, status: 200, body: #"{"activityId":43}"#)
      },
      readStoredCredential: { _ in try await keychain.read() })
    do {
      try await client.verify(activityID: "42")
      XCTFail("A forbidden activity was verified")
    } catch GarminConnectError.authenticationRequired {}
    try await client.verify(activityID: "43")
  }

  func testAnUploadIsNeverResentAfterAnAuthRejection() async throws {
    let directory = try privateDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let source = directory.appendingPathComponent("garmin_tokens.json")
    let anchor = credential(account: "person-a", issued: -120, expires: 600, now: .now)
    let refreshed = credential(account: "person-a", issued: -10, expires: 900, now: .now)
    let askGarmin: @Sendable (URLRequest) async throws -> (Data, URLResponse) = { request in
      if request.value(forHTTPHeaderField: "Authorization") == "Bearer \(anchor.token)" {
        try Self.write(refreshed, to: source)
        return try Self.response(request, status: 401)
      }
      return try Self.response(request, status: 409)
    }
    let client = GarminConnectClient(
      managedSession: GarminManagedSession(url: source), requestData: askGarmin
    ) { _ in anchor }
    let root = (0..<6).reduce(URL(fileURLWithPath: #filePath)) { url, _ in
      url.deletingLastPathComponent()
    }
    let activity = root.appendingPathComponent("quartz/util/fixtures/wahoo-garmin-stamina.fit")
    do {
      _ = try await client.upload(file: activity)
      XCTFail("Garmin's rejected upload was sent again")
    } catch GarminConnectError.authenticationRequired {}
    let available = await client.hasSession()
    XCTAssertTrue(available)
    let newClient = GarminConnectClient(
      managedSession: GarminManagedSession(url: source), requestData: askGarmin
    ) { _ in anchor }
    let receipt = try await newClient.upload(file: activity)
    XCTAssertTrue(receipt.duplicate)
  }

  private static func response(_ request: URLRequest, status: Int, body: String = "") throws
    -> (Data, URLResponse)
  {
    let url = try XCTUnwrap(request.url)
    let status = try XCTUnwrap(
      HTTPURLResponse(
        url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: nil))
    return (Data(body.utf8), status)
  }

  private func withSource(_ run: (GarminManagedSession, URL) throws -> Void) throws {
    let directory = try privateDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("garmin_tokens.json")
    try run(GarminManagedSession(url: file), file)
  }

  private func privateDirectory() throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    return directory
  }

  private func credential(
    account: String, issued: Int, expires: Int, now: Date? = nil
  ) -> GarminAccessCredential {
    let now = now ?? self.now
    let epoch = Int(now.timeIntervalSince1970)
    let payload = """
      {"iss":"https://garmin.example","garmin_guid":"\(account)","iat":\(epoch + issued),"exp":\(epoch + expires)}
      """
    let encoded = Data(payload.utf8).base64EncodedString()
      .replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_")
      .replacingOccurrences(of: "=", with: "")
    return GarminAccessCredential(
      token: "e30.\(encoded).signature", expiresAt: now.addingTimeInterval(TimeInterval(expires)))
  }

  private static func write(_ credential: GarminAccessCredential, to file: URL, mode: Int = 0o600)
    throws
  {
    let data = Data(
      #"{"di_token":"\#(credential.token)","refresh_token":"intentionally-ignored"}"#.utf8)
    try data.write(to: file)
    try FileManager.default.setAttributes([.posixPermissions: mode], ofItemAtPath: file.path)
  }
}
