import { buildSelect, type SelectGroup } from '../../controls/select'

/** Mount the Garden control in a settings row, keeping the row's server-rendered value until mount. */
export const solverSelect =
  (signal: AbortSignal, update: () => void) =>
  <T>(cell: HTMLElement, groups: SelectGroup<T>[], selected: T, change: (value: T) => void) => {
    const picker = buildSelect({
      id: `${cell.id}-options`,
      label: cell.dataset.label ?? cell.previousElementSibling?.textContent ?? cell.id,
      groups,
      selected,
      floating: true,
      onSelect: value => {
        change(value)
        update()
      },
    })
    cell.replaceChildren(picker.element)
    signal.addEventListener('abort', picker.mount(), { once: true })
    return picker
  }
