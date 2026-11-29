import Foundation
import Security

public struct UploadReceipt: Sendable {
  public let activityID: String?
  public let duplicate: Bool

  public init(activityID: String?, duplicate: Bool) {
    self.activityID = activityID
    self.duplicate = duplicate
  }
}

public enum GarminConnectError: Error, LocalizedError {
  case authenticationRequired
  case invalidSession
  case credentialStorage(Int32)
  case invalidFile
  case rejected(Int)
  case malformedResponse
  case importFailed
  case uncertain
  case verificationFailed
  case unregisteredWorkoutDevice
  case workoutCalendarMismatch

  public var errorDescription: String? {
    switch self {
    case .authenticationRequired:
      return "Refresh your Garden Garmin session or import a current access token."
    case .invalidSession:
      return "The selected file does not contain a valid, unexpired Garmin access token."
    case .credentialStorage(let status):
      if status == errSecInteractionNotAllowed {
        return "Unlock Keychain or import your Garmin session again."
      }
      return "Keychain could not store or read the Garmin session (\(status))."
    case .invalidFile: return "Select a readable, nonempty FIT file smaller than 100 MB."
    case .rejected(let status): return "Garmin rejected the request (HTTP \(status))."
    case .malformedResponse: return "Garmin returned an unexpected response."
    case .importFailed:
      return "Garmin reported an import failure. The recording remains stored locally."
    case .uncertain:
      return
        "Upload outcome is uncertain. Check Garmin Connect before retrying; the recording remains stored locally."
    case .verificationFailed: return "The Garmin activity could not be verified."
    case .unregisteredWorkoutDevice:
      return "The connected watch is not registered to this Garmin Connect account."
    case .workoutCalendarMismatch:
      return "A Garmin workout file does not match its training calendar entry. Retry the sync."
    }
  }
}

private final class RejectRedirects: NSObject, URLSessionTaskDelegate {
  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest,
    completionHandler: @escaping (URLRequest?) -> Void
  ) {
    completionHandler(nil)
  }
}

public actor GarminConnectClient {
  private let credentials = CredentialStore()
  private let readStoredCredential: @Sendable (Bool) async throws -> GarminAccessCredential?
  private let managedSession: GarminManagedSession
  private var credentialTask: Task<GarminAccessCredential?, Error>?
  private var managedCredential: GarminAccessCredential?
  private var rejectedCredentials: [String: Date] = [:]
  private let requestData: @Sendable (URLRequest) async throws -> (Data, URLResponse)

  public init() {
    self.init(managedSession: .garden) { try await CredentialStore().read(interactive: $0) }
  }

  init(
    managedSession: GarminManagedSession,
    requestData: (@Sendable (URLRequest) async throws -> (Data, URLResponse))? = nil,
    readStoredCredential: @escaping @Sendable (Bool) async throws -> GarminAccessCredential?
  ) {
    self.managedSession = managedSession
    self.readStoredCredential = readStoredCredential
    if let requestData {
      self.requestData = requestData
      return
    }
    let configuration = URLSessionConfiguration.ephemeral
    configuration.timeoutIntervalForRequest = 45
    configuration.timeoutIntervalForResource = 120
    configuration.httpCookieStorage = nil
    configuration.httpShouldSetCookies = false
    configuration.urlCache = nil
    let session = URLSession(
      configuration: configuration, delegate: RejectRedirects(), delegateQueue: nil)
    self.requestData = { try await session.data(for: $0) }
  }

  public func connectionStatus() async -> String {
    do {
      guard let credential = try await currentCredential() else { return "not connected" }
      guard isUsable(credential) else { return "session expired" }
      return "session saved"
    } catch { return "keychain unavailable" }
  }

  public func hasSession() async -> Bool {
    guard let credential = try? await currentCredential() else { return false }
    return isUsable(credential)
  }

  public func refreshSession() async -> String {
    credentialTask = nil
    return await connectionStatus()
  }

  public func authorizeSession() async -> String {
    let read = readStoredCredential
    credentialTask = Task { try await read(true) }
    return await connectionStatus()
  }

  private func currentCredential() async throws -> GarminAccessCredential? {
    guard let anchor = try await storedCredential() else { return nil }
    // Hold on to the last accepted token if the owner's file is temporarily unavailable.
    let previous =
      managedCredential.flatMap { $0.isNewerAccessToken(for: anchor) ? $0 : nil } ?? anchor
    if let replacement = managedSession.replacement(
      for: previous, excluding: Set(rejectedCredentials.keys), at: .now)
    {
      managedCredential = replacement
      return replacement
    }
    return isUsable(previous) ? previous : anchor
  }

  private func isUsable(_ credential: GarminAccessCredential) -> Bool {
    credential.isUsable(at: .now) && rejectedCredentials[credential.token] == nil
  }

  private func storedCredential() async throws -> GarminAccessCredential? {
    if let credentialTask { return try await credentialTask.value }
    let read = readStoredCredential
    let task = Task { try await read(false) }
    credentialTask = task
    return try await task.value
  }

  public func importSession(from url: URL) async throws {
    try Task.checkCancellation()
    let accessed = url.startAccessingSecurityScopedResource()
    defer { if accessed { url.stopAccessingSecurityScopedResource() } }
    let credential = try GarminAccessCredential.read(from: url)
    try await credentials.save(credential)
    managedCredential = nil
    credentialTask = Task { credential }
  }

  public func upload(file url: URL) async throws -> UploadReceipt {
    try Task.checkCancellation()
    guard url.isFileURL, url.pathExtension.lowercased() == "fit" else {
      throw GarminConnectError.invalidFile
    }
    let values = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
    guard values.isRegularFile == true, let size = values.fileSize, size > 0, size < 100_000_000
    else {
      throw GarminConnectError.invalidFile
    }
    let bytes = try Data(contentsOf: url)
    try FITInspector.validateActivity(bytes)
    let boundary = "Tether-" + UUID().uuidString
    let filename = url.lastPathComponent.replacingOccurrences(of: "\"", with: "_")
      .replacingOccurrences(of: "\r", with: "_").replacingOccurrences(of: "\n", with: "_")
    var body = Data(
      "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"\(filename)\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        .utf8)
    body.append(bytes)
    body.append(Data("\r\n--\(boundary)--\r\n".utf8))
    let credential = try await validCredential()
    var request = try authenticatedRequest(path: "/upload-service/upload", credential: credential)
    request.httpMethod = "POST"
    request.setValue(
      "multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
    request.httpBody = body
    let result: (Data, HTTPURLResponse)
    do { result = try await perform(request) } catch { throw GarminConnectError.uncertain }
    if result.1.statusCode == 401 { recordRejectedCredential(credential) }
    do {
      return try await withThrowingTaskGroup(of: UploadReceipt.self) { group in
        group.addTask {
          try await self.resolveImport(data: result.0, response: result.1, credential: credential)
        }
        group.addTask {
          try await Task.sleep(for: .seconds(240))
          throw GarminConnectError.uncertain
        }
        defer { group.cancelAll() }
        guard let receipt = try await group.next() else { throw GarminConnectError.uncertain }
        return receipt
      }
    } catch is CancellationError {
      throw GarminConnectError.uncertain
    }
  }

  public func reconcile(file: URL, filename: String) async throws -> String? {
    try await withThrowingTaskGroup(of: String?.self) { group in
      group.addTask { try await self.findExisting(file: file, filename: filename) }
      group.addTask {
        try await Task.sleep(for: .seconds(230))
        throw GarminConnectError.uncertain
      }
      defer { group.cancelAll() }
      return try await group.next() ?? nil
    }
  }

  private func findExisting(file: URL, filename: String) async throws -> String? {
    try await withReadCredential { credential in
      try await self.findExisting(file: file, filename: filename, credential: credential)
    }
  }

  private func findExisting(file: URL, filename: String, credential: GarminAccessCredential)
    async throws -> String?
  {
    let id = try await GarminReconciliation.findMatch(file: file, filename: filename) { path in
      try await self.readData(
        path: path, credential: credential,
        accept: path.hasPrefix("/download-service/") ? "*/*" : "application/json")
    }
    if let id { try await verify(activityID: id, credential: credential) }
    return id
  }

  public func verify(activityID: String) async throws {
    try await withReadCredential { credential in
      try await self.verify(activityID: activityID, credential: credential)
    }
  }

  private func verify(activityID: String, credential: GarminAccessCredential) async throws {
    guard let number = UInt64(activityID), number > 0 else {
      throw GarminConnectError.verificationFailed
    }
    let request = try authenticatedRequest(
      path: "/activity-service/activity/\(number)", credential: credential)
    let (data, response) = try await performRead(request)
    guard response.statusCode == 200 else { throw GarminConnectError.verificationFailed }
    struct Activity: Decodable { let activityId: UInt64 }
    guard let activity = try? JSONDecoder().decode(Activity.self, from: data),
      activity.activityId == number
    else {
      throw GarminConnectError.verificationFailed
    }
  }

  public func fetchWorkoutCalendar(deviceID: UInt64) async throws -> GarminWorkoutCalendar {
    try await withReadCredential { credential in
      try await self.fetchWorkoutCalendar(deviceID: deviceID, credential: credential)
    }
  }

  private func fetchWorkoutCalendar(deviceID: UInt64, credential: GarminAccessCredential)
    async throws -> GarminWorkoutCalendar
  {
    // Keep the account used for registration and the downloads fixed across actor suspension.
    let registry = try await readData(
      path: "/device-service/deviceregistration/devices", credential: credential)
    try GarminWorkoutCalendar.verifyRegistration(deviceID, in: registry)
    let schedule = try await readData(
      path: "/workout-service/schedule/export/FIT?includeTP=true&deviceId=\(deviceID)",
      credential: credential, accept: "*/*")
    return try await GarminWorkoutCalendar.prepare(schedule: schedule) { workoutID in
      try await self.readData(
        path: "/workout-service/workout/FIT/\(workoutID)?deviceId=\(deviceID)",
        credential: credential, accept: "*/*")
    }
  }

  private func readData(
    path: String, credential: GarminAccessCredential, accept: String = "application/json"
  ) async throws -> Data {
    var request = try authenticatedRequest(path: path, credential: credential)
    request.setValue(accept, forHTTPHeaderField: "Accept")
    let (data, response) = try await performRead(request)
    guard response.statusCode == 200 else { throw GarminConnectError.rejected(response.statusCode) }
    return data
  }

  private func authenticatedRequest(path: String, credential: GarminAccessCredential)
    throws -> URLRequest
  {
    guard let url = URL(string: "https://connectapi.garmin.com" + path) else {
      throw GarminConnectError.malformedResponse
    }
    return authenticatedRequest(url: url, credential: credential)
  }

  private func validCredential() async throws -> GarminAccessCredential {
    guard let credential = try await currentCredential(), isUsable(credential) else {
      throw GarminConnectError.authenticationRequired
    }
    return credential
  }

  private func withReadCredential<T>(_ read: (GarminAccessCredential) async throws -> T)
    async throws -> T
  {
    let credential = try await validCredential()
    do { return try await read(credential) } catch GarminConnectError.rejected(let status)
      where status == 401 || status == 403
    {
      if status == 401 { recordRejectedCredential(credential) }
      guard let replacement = try await currentCredential(), isUsable(replacement),
        replacement.isNewerAccessToken(for: credential)
      else { throw GarminConnectError.authenticationRequired }
      do { return try await read(replacement) } catch GarminConnectError.rejected(let status)
        where status == 401 || status == 403
      {
        if status == 401 { recordRejectedCredential(replacement) }
        throw GarminConnectError.authenticationRequired
      }
    }
  }

  private func recordRejectedCredential(_ credential: GarminAccessCredential) {
    let now = Date.now
    rejectedCredentials = rejectedCredentials.filter { $0.value > now }
    if credential.expiresAt > now { rejectedCredentials[credential.token] = credential.expiresAt }
    credentialTask = nil
  }

  private func authenticatedRequest(url: URL, credential: GarminAccessCredential) -> URLRequest {
    var request = URLRequest(url: url)
    request.setValue("Bearer \(credential.token)", forHTTPHeaderField: "Authorization")
    request.setValue("application/json", forHTTPHeaderField: "Accept")
    request.setValue("GCM-Android-5.23", forHTTPHeaderField: "User-Agent")
    request.setValue(
      "com.garmin.android.apps.connectmobile/5.23; ; Google/sdk_gphone64_arm64/google; Android/33; Dalvik/2.1.0",
      forHTTPHeaderField: "X-Garmin-User-Agent")
    request.setValue("10861", forHTTPHeaderField: "X-Garmin-Paired-App-Version")
    request.setValue("Android", forHTTPHeaderField: "X-Garmin-Client-Platform")
    request.setValue("10861", forHTTPHeaderField: "X-App-Ver")
    request.setValue("en", forHTTPHeaderField: "X-Lang")
    request.setValue("GC5", forHTTPHeaderField: "X-GCExperience")
    request.setValue("en-US,en;q=0.9", forHTTPHeaderField: "Accept-Language")
    return request
  }

  private func perform(_ request: URLRequest) async throws -> (Data, HTTPURLResponse) {
    try Task.checkCancellation()
    let (data, response) = try await requestData(request)
    guard let http = response as? HTTPURLResponse else {
      throw GarminConnectError.malformedResponse
    }
    return (data, http)
  }

  private func performRead(_ request: URLRequest) async throws -> (Data, HTTPURLResponse) {
    let result = try await perform(request)
    let status = result.1.statusCode
    if status == 401 || status == 403 { throw GarminConnectError.rejected(status) }
    return result
  }

  private func checkAuthorization(_ response: HTTPURLResponse) throws {
    if response.statusCode == 401 || response.statusCode == 403 {
      throw GarminConnectError.authenticationRequired
    }
  }

  private func resolveImport(
    data: Data, response: HTTPURLResponse, credential: GarminAccessCredential
  ) async throws -> UploadReceipt {
    var data = data
    var response = response
    var pollURL: URL?
    for attempt in 0...60 {
      if pollURL != nil && (response.statusCode == 401 || response.statusCode == 403) {
        if response.statusCode == 401 { recordRejectedCredential(credential) }
        throw GarminConnectError.uncertain
      }
      try checkAuthorization(response)
      if response.statusCode == 409 { return duplicateReceipt(data: data) }
      if response.statusCode == 202 {
        guard attempt < 60 else { throw GarminConnectError.uncertain }
        if pollURL == nil {
          guard let location = response.value(forHTTPHeaderField: "Location"),
            let url = URL(string: location, relativeTo: response.url)?.absoluteURL,
            url.scheme == "https", url.host == "connectapi.garmin.com",
            url.port == nil || url.port == 443, url.user == nil, url.password == nil,
            url.path.hasPrefix("/upload-service/status/")
              || url.path.hasPrefix("/activity-service/activity/status/")
          else {
            throw GarminConnectError.uncertain
          }
          pollURL = url
        }
        let advertised =
          Double(response.value(forHTTPHeaderField: "Location-In-Milliseconds") ?? "") ?? 1000
        let delay = advertised.isFinite && advertised > 0 ? min(10000, max(1, advertised)) : 1000
        do {
          try await Task.sleep(nanoseconds: UInt64(delay * 1_000_000))
          guard let pollURL else { throw GarminConnectError.uncertain }
          (data, response) = try await perform(
            authenticatedRequest(url: pollURL, credential: credential))
        } catch { throw GarminConnectError.uncertain }
        continue
      }
      guard response.statusCode == 200 || response.statusCode == 201 else {
        if pollURL != nil || response.statusCode >= 500 { throw GarminConnectError.uncertain }
        throw GarminConnectError.rejected(response.statusCode)
      }
      guard
        response.value(forHTTPHeaderField: "Content-Type")?.lowercased().contains("json") == true
      else {
        throw GarminConnectError.uncertain
      }
      struct Result: Decodable {
        struct Success: Decodable { let internalId: UInt64 }
        struct Failure: Decodable {
          let status: Int?
          let statusCode: Int?
          var isConflict: Bool { status == 409 || statusCode == 409 }
        }
        let successes: [Success]?
        let failures: [Failure]?
      }
      struct Envelope: Decodable {
        struct Nested: Decodable { let detailedImportResult: Result? }
        let detailedImportResult: Result?
        let data: Nested?
      }
      guard let envelope = try? JSONDecoder().decode(Envelope.self, from: data),
        let result = envelope.detailedImportResult ?? envelope.data?.detailedImportResult
      else {
        throw GarminConnectError.uncertain
      }
      if let failures = result.failures, !failures.isEmpty {
        guard result.successes?.isEmpty != false else { throw GarminConnectError.uncertain }
        if failures.count == 1, failures[0].isConflict, result.successes?.isEmpty != false {
          return UploadReceipt(activityID: nil, duplicate: true)
        }
        throw GarminConnectError.importFailed
      }
      guard let successes = result.successes, successes.count == 1,
        let success = successes.first, success.internalId > 0
      else { throw GarminConnectError.uncertain }
      return UploadReceipt(activityID: String(success.internalId), duplicate: false)
    }
    throw GarminConnectError.uncertain
  }

  private func duplicateReceipt(data: Data) -> UploadReceipt {
    struct ImportResult: Decodable {
      struct Success: Decodable {}
      struct Failure: Decodable {
        struct Message: Decodable { let code: Int }
        let internalId: UInt64
        let messages: [Message]
      }
      let successes: [Success]
      let failures: [Failure]
    }
    struct Envelope: Decodable {
      struct Nested: Decodable { let detailedImportResult: ImportResult? }
      let detailedImportResult: ImportResult?
      let data: Nested?
    }
    guard let envelope = try? JSONDecoder().decode(Envelope.self, from: data),
      let result = envelope.detailedImportResult ?? envelope.data?.detailedImportResult,
      result.successes.isEmpty, result.failures.count == 1,
      let failure = result.failures.first, failure.internalId > 0,
      !failure.messages.isEmpty, failure.messages.allSatisfy({ $0.code == 202 })
    else {
      return UploadReceipt(activityID: nil, duplicate: true)
    }
    return UploadReceipt(activityID: String(failure.internalId), duplicate: true)
  }
}
