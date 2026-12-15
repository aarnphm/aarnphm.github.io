import type { MaintenanceDocument } from './document'
import { shiftIsoDay } from '../local-date'
import { isRecord, type UnknownRecord } from '../type-guards'

export interface UsageRange {
  start: string
  end: string | null
}

export interface DistanceRecord {
  label: string
  bikeId: string
  includeVirtual: boolean
  target: UnknownRecord
  ranges: UsageRange[]
  group?: string
  replacementWins?: boolean
  replacementDate?: string
}

export const lastDate = '9999-12-31'

export function bikeId(value: unknown): string {
  if (typeof value !== 'string' || !/^b\d+$/.test(value))
    throw new Error('Maintenance record requires a Strava bikeId (b followed by digits)')
  return value
}

export function localDate(value: unknown): string {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value))
    throw new Error(`Invalid maintenance date: ${String(value)}`)
  const date = new Date(`${value}T00:00:00Z`)
  if (!Number.isFinite(date.getTime()) || date.toISOString().slice(0, 10) !== value)
    throw new Error(`Invalid maintenance date: ${value}`)
  return value
}

function range(value: UnknownRecord): UsageRange {
  const start = localDate(value.start)
  const end = value.end == null ? null : localDate(value.end)
  if (end && end < start) throw new Error(`Maintenance range ends before it starts: ${start}`)
  return { start, end }
}

function ranges(value: UnknownRecord): UsageRange[] {
  if (value.range === undefined) return [range(value)]
  if (!Array.isArray(value.range)) throw new Error('Maintenance range must be a list')
  const result: UsageRange[] = []
  let current: UnknownRecord = {}
  for (const fields of value.range) {
    if (!isRecord(fields)) throw new Error('Maintenance range fields must be mappings')
    if (Object.hasOwn(fields, 'start') && Object.hasOwn(current, 'start')) {
      result.push(range(current))
      current = {}
    }
    Object.assign(current, fields)
  }
  if (Object.keys(current).length) result.push(range(current))
  return result
}

export function intersection(left: UsageRange, right: UsageRange): UsageRange | null {
  const start = left.start > right.start ? left.start : right.start
  const end = (left.end ?? lastDate) < (right.end ?? lastDate) ? left.end : right.end
  return start <= (end ?? lastDate) ? { start, end } : null
}

function components(section: string, values: unknown, replacementWins = false): DistanceRecord[] {
  if (!Array.isArray(values)) throw new Error(`${section} must be a list of component records`)
  return values.map((fields, index) => {
    if (!Array.isArray(fields) || !fields.length || !fields.every(isRecord))
      throw new Error(`${section}.${index + 1} must be a list of field mappings`)
    const value: UnknownRecord = Object.assign({}, ...fields)
    const target = fields.find(field => Object.hasOwn(field, 'distance')) ?? fields[0]
    return {
      label: `${section}.${index + 1} ${String(value.type ?? '')}`.trimEnd(),
      bikeId: bikeId(value.bikeId),
      // The Cog setup uses the drivetrain and saddle; wheels and brakes stay stationary.
      includeVirtual: ['OSPW', 'bottom bracket', 'chainrings', 'saddle'].includes(section),
      target,
      ranges: ranges(value),
      group: section,
      replacementWins,
    }
  })
}

function chainHistory([id, chain]: [string, unknown]) {
  if (!isRecord(chain)) throw new Error(`Invalid maintenance chain ${id}`)
  const chainBikeId = bikeId(chain.bikeId)
  const since = localDate(chain.since)
  const cycles: UnknownRecord[] = []
  if (chain.cycles !== undefined) {
    if (!Array.isArray(chain.cycles) || !chain.cycles.every(isRecord))
      throw new Error(`Invalid cycles for chain ${id}`)
    cycles.push(...chain.cycles)
  }
  const intervals = cycles.map((cycle, index) =>
    range({ start: cycle.start ?? (index === 0 ? since : cycles[index - 1].end), end: cycle.end }),
  )
  const usage =
    chain.range !== undefined
      ? ranges(chain)
      : chain.status === 'backup'
        ? []
        : chain.status === 'active'
          ? [{ start: since, end: null }]
          : intervals.length
            ? intervals
            : [{ start: since, end: null }]
  const open = usage.filter(period => period.end === null)
  const current = intervals.filter(cycle => cycle.end === null)
  const waxStart = current.length === 1 ? current[0].start : undefined
  return { id, chain, chainBikeId, cycles, intervals, usage, open, waxStart }
}

function reconcileRotation(
  document: MaintenanceDocument,
  group: ReturnType<typeof chainHistory>[],
) {
  const active = group.filter(entry => entry.chain.status === 'active')
  const backups = group.filter(entry => entry.chain.status === 'backup' && entry.open.length)
  if (active.length !== 1 || backups.length !== 1) return
  const [incoming] = active
  const [outgoing] = backups
  if (outgoing.open.length !== 1 || incoming.open.length > 1) return

  // Waxing a spare alone says nothing about when it went on the bike. Without
  // an explicit installation, require a new, shared cycle on the swapped pair.
  const installed = incoming.open[0]
  const sharedWax = incoming.waxStart === outgoing.waxStart ? incoming.waxStart : undefined
  const start = installed?.start ?? sharedWax
  const [previous] = outgoing.open
  if (
    !start ||
    start <= previous.start ||
    (!installed && incoming.usage.some(period => period.end && period.end >= start))
  ) {
    console.warn(
      `[maintenance] ${incoming.chainBikeId}: record the usage ranges for chain ${outgoing.id} → ${incoming.id}; no clear swap date`,
    )
    return
  }

  if (!Array.isArray(outgoing.chain.range)) return
  // The range may split start and end across mappings, or omit the open end.
  const fields = outgoing.chain.range.filter(isRecord)
  const openEnd =
    fields.find(field => field.end === null) ??
    fields.find(field => field.start === previous.start && field.end === undefined)
  if (!openEnd) return
  if (!installed) {
    if (!Array.isArray(incoming.chain.range)) return
    document.appendRange(incoming.chain.range, start)
    incoming.usage.push({ start, end: null })
  }
  // Usage is inclusive. The incoming chain owns every ride on the swap day.
  previous.end = shiftIsoDay(start, -1)
  document.closeRange(openEnd, previous.end)
}

function chains(values: unknown, document: MaintenanceDocument): DistanceRecord[] {
  if (!isRecord(values)) throw new Error('Maintenance chains must be a mapping')
  const histories = Object.entries(values).map(chainHistory)
  for (const group of Map.groupBy(histories, entry => entry.chainBikeId).values())
    reconcileRotation(document, group)

  const result: DistanceRecord[] = []
  for (const { id, chain, chainBikeId, cycles, intervals, usage } of histories) {
    result.push({
      label: `chain.${id}`,
      bikeId: chainBikeId,
      includeVirtual: true,
      target: chain,
      ranges: usage,
      group: 'chain',
    })
    for (const [index, cycle] of cycles.entries()) {
      result.push({
        label: `chain.${id}.cycle.${index + 1}`,
        bikeId: chainBikeId,
        includeVirtual: true,
        target: cycle,
        ranges: usage.flatMap(period => {
          const overlap = intersection(period, intervals[index])
          return overlap ? [overlap] : []
        }),
        group: `chain.${id}.cycles`,
        replacementWins: true,
        replacementDate: intervals[index].start,
      })
    }
  }
  return result
}

export function distanceRecords(document: MaintenanceDocument): DistanceRecord[] {
  const { maintenance } = document
  const records: DistanceRecord[] = []
  for (const [section, value] of Object.entries(maintenance)) {
    if (section === 'chain') records.push(...chains(value, document))
    else if (section === 'tires') {
      if (!isRecord(value)) throw new Error('Maintenance tires must be a mapping')
      for (const [position, parts] of Object.entries(value)) {
        if (!isRecord(parts)) throw new Error(`Invalid tire records at ${position}`)
        for (const [part, entries] of Object.entries(parts))
          records.push(...components(`tires.${position}.${part}`, entries, part === 'tires'))
      }
    } else if (section !== 'service' && Array.isArray(value))
      records.push(...components(section, value))
  }
  if (maintenance.service !== undefined) {
    if (!isRecord(maintenance.service)) throw new Error('Maintenance service must be a mapping')
    for (const [bike, services] of Object.entries(maintenance.service)) {
      if (services === null) continue
      if (!Array.isArray(services) || !services.every(isRecord))
        throw new Error(`Invalid maintenance services for ${bike}`)
      for (const service of services) {
        const serviceBikeId = bikeId(service.bikeId)
        const firstUsage = records
          .filter(record => record.bikeId === serviceBikeId)
          .flatMap(record => record.ranges.map(period => period.start))
          .sort()[0]
        const end = localDate(service.date)
        if (!firstUsage)
          throw new Error(`Service mileage needs an installation date for ${serviceBikeId}`)
        records.push({
          label: `service.${bike}.${end}`,
          bikeId: serviceBikeId,
          includeVirtual: true,
          target: service,
          ranges: [{ start: firstUsage, end }],
        })
      }
    }
  }
  return records
}
