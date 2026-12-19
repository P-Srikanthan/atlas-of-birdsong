// Natural-history mineral pigment palette for avian orders (RGB 0-255)
// Tuned for archival cotton paper (#f5f1e8) with crisp perceptual separation
const ORDER_PALETTE: Record<string, [number, number, number]> = {
  Passeriformes: [47, 93, 140],     // Prussian slate blue (songbirds)
  Apodiformes: [42, 127, 98],       // Verdigris (hummingbirds & swifts)
  Piciformes: [194, 89, 41],        // Burnt sienna (woodpeckers & toucans)
  Psittaciformes: [107, 142, 35],   // Olive chartreuse (parrots)
  Strigiformes: [109, 76, 125],     // Deep plum (owls)
  Accipitriformes: [166, 50, 50],   // Carmine rust (hawks & eagles)
  Falconiformes: [184, 64, 94],     // Rose madder (falcons)
  Charadriiformes: [36, 123, 160],  // Cerulean (shorebirds & gulls)
  Columbiformes: [158, 82, 116],    // Mauve clay (pigeons & doves)
  Galliformes: [181, 131, 25],      // Raw ochre (pheasants & grouse)
  Anseriformes: [30, 111, 115],     // Deep teal (waterfowl)
  Cuculiformes: [72, 84, 140],      // Indigo (cuckoos)
  Coraciiformes: [23, 126, 137],    // Peacock teal (kingfishers)
  Caprimulgiformes: [94, 84, 142],  // Dusk violet (nightjars)
  Gruiformes: [201, 111, 59],       // Warm terracotta (cranes & rails)
  Pelecaniformes: [58, 124, 165],   // Steel blue (herons & pelicans)
  Trogoniformes: [46, 125, 79],     // Viridian (trogons)
  Bucerotiformes: [179, 106, 27],   // Amber ochre (hornbills)
};

const FALLBACK_COLORS: [number, number, number][] = [
  [107, 101, 91],
  [138, 112, 76],
  [148, 86, 62],
  [64, 115, 102],
  [104, 88, 130],
  [156, 78, 96],
  [54, 102, 128],
];

function hashOrder(s: string): number {
  let h = 0;
  for (let i = 0; i < s.length; i++) {
    h = (h * 31 + s.charCodeAt(i)) | 0;
  }
  return Math.abs(h);
}

export function getOrderColor(order: string): [number, number, number] {
  if (ORDER_PALETTE[order]) return ORDER_PALETTE[order];
  return FALLBACK_COLORS[hashOrder(order) % FALLBACK_COLORS.length];
}

export function rgbToCss(rgb: [number, number, number], alpha = 1): string {
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
}
