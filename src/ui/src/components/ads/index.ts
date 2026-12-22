import { defineComponent } from "vue";
import { ADS_ENABLED } from "../../config/adsense";
import AdUnitImpl from "./AdUnit.vue";
import ConsentBannerImpl from "./ConsentBanner.vue";
import PageSideAdsImpl from "./PageSideAds.vue";

const Nothing = defineComponent({ render: () => null });
const ContentOnly = defineComponent({
  setup: (_, { slots }) => () => slots.default?.(),
});

// Chosen here, outside templates, so a build with ads off drops the ad components entirely.
export const AdUnit = (ADS_ENABLED ? AdUnitImpl : Nothing) as typeof AdUnitImpl;
export const ConsentBanner = (ADS_ENABLED
  ? ConsentBannerImpl
  : Nothing) as typeof ConsentBannerImpl;
export const PageSideAds = (ADS_ENABLED
  ? PageSideAdsImpl
  : ContentOnly) as typeof PageSideAdsImpl;
