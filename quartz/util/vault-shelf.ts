export interface ShelfBook {
  title: string
  words: number
}

/** Project Gutenberg texts, licence removed, counted with the same word pattern as the vault. */
const shelf: ShelfBook[] = [
  { title: 'A Modest Proposal', words: 3417 },
  { title: 'The Yellow Wallpaper', words: 6147 },
  { title: 'The Prophet', words: 12475 },
  { title: 'Metamorphosis', words: 22011 },
  { title: 'Alice in Wonderland', words: 26630 },
  { title: 'The Time Machine', words: 32613 },
  { title: 'Heart of Darkness', words: 38515 },
  { title: 'The Great Gatsby', words: 48435 },
  { title: 'Beyond Good and Evil', words: 63461 },
  { title: 'Frankenstein', words: 75078 },
  { title: 'Zarathustra', words: 111933 },
  { title: 'Pride and Prejudice', words: 127494 },
  { title: 'Dracula', words: 161343 },
  { title: 'Swann’s Way', words: 195764 },
  { title: 'Moby-Dick', words: 214030 },
  { title: 'The Idiot', words: 243808 },
  { title: 'Ulysses', words: 264288 },
  { title: 'Middlemarch', words: 318497 },
  { title: 'War and Peace', words: 564771 },
]

/** The book closest in length. */
export const shelfMate = (words: number): ShelfBook =>
  shelf.reduce((a, b) =>
    Math.abs(Math.log(b.words / words)) < Math.abs(Math.log(a.words / words)) ? b : a,
  )
