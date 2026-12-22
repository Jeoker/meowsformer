import { createRouter, createWebHistory } from "vue-router";
import TranslatePage from "../pages/TranslatePage.vue";
import AboutPage from "../pages/AboutPage.vue";
import PrivacyPage from "../pages/PrivacyPage.vue";

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: "/", name: "demo", component: TranslatePage },
    { path: "/about", name: "about", component: AboutPage },
    { path: "/privacy", name: "privacy", component: PrivacyPage },
  ],
  scrollBehavior(to) {
    if (to.hash) {
      // window.scrollTo ignores CSS scroll-margin-top, so pass it as the offset.
      const target = document.querySelector(to.hash);
      const offset = target ? parseFloat(getComputedStyle(target).scrollMarginTop) || 0 : 0;
      return { el: to.hash, top: offset, behavior: "smooth" };
    }
    return { top: 0 };
  },
});
