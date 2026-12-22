/**
 * Google AdSense — single-source configuration.
 *
 * Publisher ID: ca-pub-5131422115935645.
 * Each ad slot defaults to its real ad unit ID and can still be overridden at
 * build time via `VITE_ADSENSE_SLOT_*` environment variables.
 */

// Ads stay off while the CC BY-NC 4.0 (non-commercial) CatMeows library is served.
// Set VITE_ADS_ENABLED=true at build time to turn every ad surface back on.
export const ADS_ENABLED = import.meta.env.VITE_ADS_ENABLED === "true";

export const ADSENSE_PUBLISHER_ID_NUMERIC = "5131422115935645";

const DEFAULT_SLOT_RESULT = "9959506878";
const DEFAULT_SLOT_ABOUT_MID = "5648952118";
const DEFAULT_SLOT_ABOUT_BOTTOM = "9676435840";

export const ADSENSE_CLIENT_ID =
  `ca-pub-${ADSENSE_PUBLISHER_ID_NUMERIC}` as const;

function slotFromEnv(key: string): string | undefined {
  const v = import.meta.env[key];
  return typeof v === "string" && v.trim() ? v.trim() : undefined;
}

/** Below the translation result card on the Translate page */
export const ADSENSE_SLOT_RESULT =
  slotFromEnv("VITE_ADSENSE_SLOT_RESULT") ?? DEFAULT_SLOT_RESULT;

/** Desktop (xl+) side rails on Translate and Science pages */
export const ADSENSE_SLOT_ABOUT_MID =
  slotFromEnv("VITE_ADSENSE_SLOT_ABOUT_MID") ?? DEFAULT_SLOT_ABOUT_MID;

/** Bottom of the Science page */
export const ADSENSE_SLOT_ABOUT_BOTTOM =
  slotFromEnv("VITE_ADSENSE_SLOT_ABOUT_BOTTOM") ?? DEFAULT_SLOT_ABOUT_BOTTOM;
