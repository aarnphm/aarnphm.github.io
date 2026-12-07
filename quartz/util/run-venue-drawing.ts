// Shared by activity cards and link previews. All paths use the surrounding icon ink.
export const RUN_VENUE_VIEWBOX = '0 0 100 56'

export const RUN_VENUE_PATHS = {
  treadmill: [
    // Inclined belt housing and its two rollers.
    'M14 37.5 81 31a5.5 5.5 0 0 1 1 11L15 46a4.3 4.3 0 0 1-1-8.5Z',
    'M16 41.8h.1M81.7 36.5h.1',
    // Upright, handrail and tilted console.
    'M69 32.2 78 15.8M74.8 31.6 82.2 16.8M60 21h15',
    'm76 10 12 4-1.4 4.3-12-4Z',
    'm19 45.8-.6 2.5m59-6.1 1.4 3.5',
  ],
  track: [
    // Three lanes share the same straight and curve centres.
    'M31 6h38a22 22 0 0 1 0 44H31a22 22 0 0 1 0-44Z',
    'M31 9.8h38a18.2 18.2 0 0 1 0 36.4H31a18.2 18.2 0 0 1 0-36.4Z',
    'M31 13.6h38a14.4 14.4 0 0 1 0 28.8H31a14.4 14.4 0 0 1 0-28.8Z',
    'M31 17.4h38a10.6 10.6 0 0 1 0 21.2H31a10.6 10.6 0 0 1 0-21.2Z',
    'M67 38.6V50m-13-3.8V50m5-7.6v3.8m5-7.6v3.8',
  ],
}
