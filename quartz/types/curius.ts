interface Highlight {
  id: number
  linkId: number
  highlight: string
}

interface Topic {
  id: number
  topic: string
  slug: string
  public: boolean
}

interface FollowingUser {
  id: string
  firstName: string
  lastName: string
  userLink: string
}

export interface Trail {
  id?: number
  trailName: string
  ownerId?: number
  description?: string
  colorHex?: string
  emojiUnicode?: string
  flipped?: boolean | null
  hash: string
  slug: string
  createdDate?: string
  users?: FollowingUser[]
}

export interface TrailInfo {
  trail: Trail
  links: Map<number, Link>
}

export interface User {
  id: string
  firstName: string
  lastName: string
  userLink: string
  github?: string | null
  twitter?: string | null
  website?: string | null
  createdDate: string
  numFollowers: number
  bookmarkCount: number
}

export interface Link {
  id?: number
  createdDate?: string
  modifiedDate?: string
  link: string
  title: string
  favorite: boolean
  snippet: string
  toRead: boolean
  createdBy?: number
  metadata?: { full_text: string; author: string; page_type: string }
  lastCrawled?: string | null
  trails: Trail[]
  comments: string[]
  mentions: string[]
  topics: Topic[]
  highlights: Highlight[]
  userIds?: number[]
}

export interface Following {
  link: Pick<Link, 'id' | 'link' | 'title' | 'createdDate' | 'modifiedDate'>
  user: FollowingUser
}

export interface CuriusResponse {
  links?: Link[]
  user?: User
  following?: Following[]
  trails?: Trail[]
  hasMore?: boolean
  page?: number
}
