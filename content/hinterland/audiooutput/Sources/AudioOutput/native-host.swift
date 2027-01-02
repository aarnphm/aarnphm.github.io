import Foundation

struct BridgeRequest: Decodable {
    let type: String
    let host: String?
    let state: String?
    let detail: String?
    let outputUID: String?
    let percent: Int?
}

struct BridgeResponse: Encodable {
    let configuration: SiteConfiguration?
    let error: String?
}

enum NativeHost {
    static func run() throws {
        let input = FileHandle.standardInput
        let output = FileHandle.standardOutput
        // The native host has no AppKit event loop to drain Foundation temporaries.
        while true {
            let received = try autoreleasepool {
                guard let header = try readExactly(4, from: input) else { return false }
                let size = header.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self).littleEndian }
                guard size > 0, size <= 65536, let data = try readExactly(Int(size), from: input) else {
                    throw AudioFailure(message: "Invalid native-message length")
                }
                let encoded = try JSONEncoder().encode(response(to: data))
                var length = UInt32(encoded.count).littleEndian
                try withUnsafeBytes(of: &length) { try output.write(contentsOf: $0) }
                try output.write(contentsOf: encoded)
                return true
            }
            if !received { return }
        }
    }

    private static func response(to data: Data) -> BridgeResponse {
        do {
            let request = try JSONDecoder().decode(BridgeRequest.self, from: data)
            switch request.type {
            case "snapshot":
                return BridgeResponse(configuration: SiteRouting.snapshot(), error: nil)
            case "subscribe":
                guard let host = request.host, SiteRouting.validHost(host) else {
                    throw AudioFailure(message: "Invalid site hostname")
                }
                let configuration = try SiteRouting.update { sites in
                    if !sites.contains(where: { $0.id == host }) {
                        sites.append(SiteRule(id: host, name: host, outputUID: "", outputName: "Normal output"))
                    }
                }
                return BridgeResponse(configuration: configuration, error: nil)
            case "set-volume":
                guard let host = request.host, SiteRouting.validHost(host), let percent = request.percent,
                      (0...300).contains(percent), percent.isMultiple(of: 5) else {
                    throw AudioFailure(message: "Invalid site volume")
                }
                let configuration = try SiteRouting.update { sites in
                    guard let index = sites.firstIndex(where: { $0.id == host }) else {
                        throw AudioFailure(message: "Enable this site first.")
                    }
                    sites[index].volume = Double(percent) / 100
                }
                return BridgeResponse(configuration: configuration, error: nil)
            case "status":
                guard let host = request.host, let state = request.state, let detail = request.detail,
                      let outputUID = request.outputUID,
                      ["routing", "normal", "permission", "missing", "error", "waiting"].contains(state),
                      detail.count <= 500,
                      SiteRouting.load().sites.contains(where: { $0.id == host }) else {
                    throw AudioFailure(message: "Invalid site status")
                }
                try SiteRouting.report(SiteStatus(host: host, state: state, detail: detail,
                                                  outputUID: outputUID, updatedAt: Date()))
                return BridgeResponse(configuration: nil, error: nil)
            default:
                throw AudioFailure(message: "Unknown native-message type")
            }
        } catch { return BridgeResponse(configuration: nil, error: error.localizedDescription) }
    }

    private static func readExactly(_ count: Int, from input: FileHandle) throws -> Data? {
        var data = Data()
        while data.count < count {
            guard let chunk = try input.read(upToCount: count - data.count), !chunk.isEmpty else {
                if data.isEmpty { return nil }
                throw AudioFailure(message: "Truncated native message")
            }
            data.append(chunk)
        }
        return data
    }
}
