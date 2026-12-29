type Cell = string | number | null | undefined

function cell(value: Cell) {
  // One row is one line, so nobody can forge another person's row with a newline.
  const text = String(value ?? '').replace(/\s*\n\s*/g, ' / ')
  return /[",]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

export function toCsv(header: string[], rows: Cell[][]) {
  return [header, ...rows].map(row => row.map(cell).join(',')).join('\n')
}
