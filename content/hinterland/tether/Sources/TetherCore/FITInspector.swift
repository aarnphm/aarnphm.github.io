import Foundation

public enum FITInspector {
  public static func validateActivity(_ data: Data) throws {
    let bytes = [UInt8](data)
    guard !bytes.isEmpty else { throw FITError.truncated }
    var offset = 0
    while offset < bytes.count {
      guard offset + 12 <= bytes.count else { throw FITError.truncated }
      let header = Int(bytes[offset])
      guard header == 12 || header == 14 else { throw FITError.header }
      let length = Int(
        UInt32(bytes[offset + 4]) | UInt32(bytes[offset + 5]) << 8 | UInt32(bytes[offset + 6]) << 16
          | UInt32(bytes[offset + 7]) << 24)
      let end = offset + header + length + 2
      guard end <= bytes.count else { throw FITError.truncated }
      var activity = false
      try visitSegment(Array(bytes[offset..<end]), selecting: [0]) { message in
        if let type: UInt8 = message.value(0) {
          guard type == 4 else { throw FITError.notActivity }
          activity = true
        }
      }
      guard activity || offset != 0 else { throw FITError.notActivity }
      offset = end
    }
  }

  static func visitSegment(
    _ bytes: [UInt8], selecting globals: Set<UInt16>, visit: (Message) throws -> Void
  ) throws {
    guard bytes.count >= 14 else { throw FITError.truncated }
    let header = Int(bytes[0])
    guard header == 12 || header == 14,
      Array(bytes[8..<12]) == [46, 70, 73, 84]
    else { throw FITError.header }
    let length = Int(
      UInt32(bytes[4]) | UInt32(bytes[5]) << 8 | UInt32(bytes[6]) << 16 | UInt32(bytes[7]) << 24)
    guard length > 0, header + length + 2 == bytes.count else { throw FITError.truncated }
    guard crc(bytes) == 0 else { throw FITError.checksum }
    if header == 14, bytes[12] != 0 || bytes[13] != 0 {
      guard crc(Array(bytes[0..<14])) == 0 else { throw FITError.checksum }
    }
    var definitions: [UInt8: Definition] = [:]
    var offset = header
    let end = header + length
    while offset < end {
      let record = bytes[offset]
      offset += 1
      let compressed = record & 0x80 != 0
      let local = compressed ? (record >> 5) & 3 : record & 15
      if !compressed && record & 0x40 != 0 {
        guard offset + 5 <= end else { throw FITError.truncated }
        guard bytes[offset + 1] <= 1 else { throw FITError.header }
        let little = bytes[offset + 1] == 0
        let global =
          little
          ? UInt16(bytes[offset + 2]) | UInt16(bytes[offset + 3]) << 8
          : UInt16(bytes[offset + 2]) << 8 | UInt16(bytes[offset + 3])
        let count = Int(bytes[offset + 4])
        offset += 5
        guard offset + count * 3 <= end else { throw FITError.truncated }
        var fields: [Field] = []
        for _ in 0..<count {
          fields.append(Field(number: bytes[offset], size: Int(bytes[offset + 1])))
          offset += 3
        }
        var developerLength = 0
        if record & 0x20 != 0 {
          guard offset < end else { throw FITError.truncated }
          let developers = Int(bytes[offset])
          offset += 1
          guard offset + developers * 3 <= end else { throw FITError.truncated }
          for _ in 0..<developers {
            developerLength += Int(bytes[offset + 1])
            offset += 3
          }
        }
        definitions[local] = Definition(
          global: global, littleEndian: little, fields: fields, developerLength: developerLength)
      } else {
        guard let definition = definitions[local] else { throw FITError.header }
        let start = offset
        for field in definition.fields where !(compressed && field.number == 253) {
          offset += field.size
        }
        guard offset + definition.developerLength <= end else { throw FITError.truncated }
        if globals.contains(definition.global) {
          try visit(
            Message(
              definition: definition, bytes: bytes, start: start, compressed: compressed))
        }
        offset += definition.developerLength
      }
    }
  }

  fileprivate struct Field {
    let number: UInt8
    let size: Int
  }

  fileprivate struct Definition {
    let global: UInt16
    let littleEndian: Bool
    let fields: [Field]
    let developerLength: Int
  }

  struct Message {
    fileprivate let definition: Definition
    fileprivate let bytes: [UInt8]
    fileprivate let start: Int
    fileprivate let compressed: Bool

    var number: UInt16 { definition.global }

    func value<T: FixedWidthInteger & UnsignedInteger>(_ number: UInt8) -> T? {
      guard let range = fieldRange(number, size: MemoryLayout<T>.size) else { return nil }
      var result: T = 0
      for (index, byte) in bytes[range].enumerated() {
        let shift = definition.littleEndian ? index : range.count - 1 - index
        result |= T(byte) << (shift * 8)
      }
      return result
    }

    func fieldRange(_ number: UInt8, size: Int) -> Range<Int>? {
      var offset = start
      for field in definition.fields where !(compressed && field.number == 253) {
        if field.number == number {
          guard field.size == size else { return nil }
          return offset..<(offset + size)
        }
        offset += field.size
      }
      return nil
    }
  }

  private static func crc(_ bytes: [UInt8]) -> UInt16 {
    var value: UInt16 = 0
    for byte in bytes {
      value ^= UInt16(byte)
      for _ in 0..<8 { value = value & 1 == 1 ? (value >> 1) ^ 0xa001 : value >> 1 }
    }
    return value
  }

  public enum FITError: LocalizedError {
    case header, truncated, checksum, notActivity
    public var errorDescription: String? {
      switch self {
      case .header: return "The file has an invalid FIT header or record definition."
      case .truncated: return "The FIT file is incomplete. Read it from the watch again."
      case .checksum: return "The FIT checksum failed. The file was not uploaded."
      case .notActivity: return "This FIT file is not a recorded activity."
      }
    }
  }
}
