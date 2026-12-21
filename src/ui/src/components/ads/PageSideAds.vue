<script setup lang="ts">
import { ref, onMounted, onUnmounted } from "vue";
import AdUnit from "./AdUnit.vue";
import { ADSENSE_SLOT_ABOUT_MID } from "../../config/adsense";

withDefaults(
  defineProps<{
    /** Defaults to `ADSENSE_SLOT_ABOUT_MID` (`VITE_ADSENSE_SLOT_ABOUT_MID`). */
    railSlotId?: string;
  }>(),
  {
    railSlotId: ADSENSE_SLOT_ABOUT_MID,
  },
);

const DESKTOP_RAIL_QUERY = "(min-width: 1280px)";
const isDesktopRail = ref(
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia(DESKTOP_RAIL_QUERY).matches
    : false,
);

let mediaQuery: MediaQueryList | null = null;

function handleViewportChange(event: MediaQueryListEvent) {
  isDesktopRail.value = event.matches;
}

onMounted(() => {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return;
  }
  mediaQuery = window.matchMedia(DESKTOP_RAIL_QUERY);
  isDesktopRail.value = mediaQuery.matches;
  mediaQuery.addEventListener("change", handleViewportChange);
});

onUnmounted(() => {
  mediaQuery?.removeEventListener("change", handleViewportChange);
  mediaQuery = null;
});
</script>

<template>
  <div
    class="mx-auto flex w-full max-w-[90rem] justify-center gap-6 xl:gap-8"
  >
    <aside
      v-if="isDesktopRail"
      class="w-[160px] shrink-0"
      aria-label="Advertisement rail"
    >
      <div class="sticky top-20 space-y-2 pt-6">
        <AdUnit
          :slot-id="railSlotId"
          format="vertical"
          :full-width-responsive="false"
        />
      </div>
    </aside>

    <div class="min-w-0 flex-1">
      <slot />
    </div>

    <aside
      v-if="isDesktopRail"
      class="w-[160px] shrink-0"
      aria-label="Advertisement rail"
    >
      <div class="sticky top-20 space-y-2 pt-6">
        <AdUnit
          :slot-id="railSlotId"
          format="vertical"
          :full-width-responsive="false"
        />
      </div>
    </aside>
  </div>
</template>
