const REGION_LABELS: Record<string, string> = {
  CA: "Canada",
  "CA-AB": "Alberta, CA",
  "CA-AB-EL": "Elk Island, AB",
  "CA-BC": "British Columbia, CA",
  "CA-BC-CV": "Comox Valley, BC",
  IN: "India",
  "US-CA": "California, US",
};

export function isRawGeoRegion(reg: string): boolean {
  return /^geo:/i.test(reg.trim());
}

export function formatRegionLabel(reg: string): string {
  const code = reg.replace(/^ebird:/i, "").trim();
  return REGION_LABELS[code] || code;
}

export function formatLicense(raw?: string | null): string {
  if (!raw) return "";
  const trimmed = raw.trim();
  if (!trimmed) return "";
  // Bare version numbers from Xeno-Canto CC-BY URLs (e.g. "4.0", "2.5")
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    return `CC BY ${trimmed}`;
  }
  const lower = trimmed.toLowerCase();
  if (lower === "cc0") return "CC0";
  if (lower === "public domain" || lower === "no restrictions") {
    return trimmed;
  }
  if (lower.startsWith("cc-by-")) {
    return `CC BY-${trimmed.slice(6).toUpperCase()}`;
  }
  if (lower === "cc-by") {
    return "CC BY";
  }
  if (lower.startsWith("by-")) {
    return `CC ${trimmed.toUpperCase()}`;
  }
  return trimmed.toUpperCase();
}

export function cleanMidWordTruncation(text: string): string {
  const trimmed = text.trim();
  if (!trimmed.endsWith("...")) return trimmed;
  const body = trimmed.slice(0, -3);
  // If the text ends in the middle of a word right before "...", trim back to the last word boundary
  if (body.length > 24 && /[A-Za-z0-9]$/.test(body)) {
    const lastSpace = body.lastIndexOf(" ");
    if (lastSpace > body.length - 16 && lastSpace > 12) {
      return `${body.slice(0, lastSpace).replace(/[,;:\-]+$/, "")}...`;
    }
  }
  return trimmed;
}
