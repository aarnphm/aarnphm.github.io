import Darwin
import Foundation

struct GarminManagedSession {
  let url: URL

  static var garden: Self {
    Self(
      url: FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(
        "workspace/garden/quartz/.quartz-cache/garmin-auth/garmin_tokens.json"))
  }

  func replacement(
    for anchor: GarminAccessCredential, excluding rejected: Set<String> = [], at now: Date
  ) -> GarminAccessCredential? {
    guard
      let newer = try? GarminAccessCredential.read(from: url, requirePrivateFile: true, at: now),
      newer.isNewerAccessToken(for: anchor), !rejected.contains(newer.token)
    else { return nil }
    return newer
  }
}

extension GarminAccessCredential {
  private struct Claims: Decodable {
    let exp: Double
    let iat: Double?
    let iss: String?
    let garminGuid: String?

    enum CodingKeys: String, CodingKey {
      case exp, iat, iss
      case garminGuid = "garmin_guid"
    }
  }

  func isUsable(at now: Date) -> Bool {
    expiresAt.timeIntervalSince(now) > 60
  }

  func isNewerAccessToken(for anchor: GarminAccessCredential) -> Bool {
    guard let current = Self.claims(in: token), let previous = Self.claims(in: anchor.token),
      let issuer = current.iss, !issuer.isEmpty, issuer == previous.iss,
      let account = current.garminGuid, !account.isEmpty, account == previous.garminGuid,
      let issued = current.iat, let previousIssue = previous.iat,
      issued.isFinite, previousIssue.isFinite, issued > previousIssue
    else { return false }
    return true
  }

  static func read(from url: URL, requirePrivateFile: Bool = false, at now: Date = .now) throws
    -> Self
  {
    let limit = 256 * 1024
    guard url.isFileURL else { throw GarminConnectError.invalidSession }
    // Check the opened inode, including after an atomic replacement of the path.
    let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
    guard fd >= 0 else { throw GarminConnectError.invalidSession }
    let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    defer { try? file.close() }
    var metadata = stat()
    guard fstat(fd, &metadata) == 0, metadata.st_mode & S_IFMT == S_IFREG,
      metadata.st_size > 0, metadata.st_size < limit,
      !requirePrivateFile || (metadata.st_uid == geteuid() && metadata.st_mode & 0o077 == 0),
      let data = try? file.read(upToCount: limit), data.count < limit
    else { throw GarminConnectError.invalidSession }

    struct AccessToken: Decodable {
      let diToken: String
      enum CodingKeys: String, CodingKey { case diToken = "di_token" }
    }
    guard let value = try? JSONDecoder().decode(AccessToken.self, from: data),
      let claims = claims(in: value.diToken)
    else { throw GarminConnectError.invalidSession }
    let credential = Self(token: value.diToken, expiresAt: Date(timeIntervalSince1970: claims.exp))
    guard credential.isUsable(at: now) else { throw GarminConnectError.invalidSession }
    return credential
  }

  private static func claims(in token: String) -> Claims? {
    let parts = token.split(separator: ".", omittingEmptySubsequences: false)
    guard parts.count == 3, parts.allSatisfy({ !$0.isEmpty }),
      !token.contains(where: { $0.isWhitespace || $0.isNewline })
    else { return nil }
    var encoded = parts[1].replacingOccurrences(of: "-", with: "+")
      .replacingOccurrences(of: "_", with: "/")
    encoded += String(repeating: "=", count: (4 - encoded.count % 4) % 4)
    guard let payload = Data(base64Encoded: encoded),
      let result = try? JSONDecoder().decode(Claims.self, from: payload), result.exp.isFinite
    else { return nil }
    return result
  }
}
