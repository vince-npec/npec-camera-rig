/* One request shared by the status strip and the overview. Never infer a camera
   failure from a browser timeout. An old response cannot keep a green display. */
(() => {
  const box = document.getElementById("camera-status");
  const count = document.querySelector(".rail-alert");
  const detailed = !!document.querySelector(".dashboard");
  let last = "", busy = false, previous, unchangedSince = 0;
  let timer;
  function show(message, urgent = false) {
    box.hidden = !message;
    box.classList.toggle("urgent", urgent);
    const label = box.querySelector("span");
    if (label.textContent !== message) label.textContent = message;
  }
  function offline() {
    show("Status unavailable. Check this screen’s connection. Retrying…", true);
    count.hidden = true;
    window.rigOffline?.(last);
  }
  async function poll() {
    if (busy) return;
    busy = true;
    clearTimeout(timer);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 6500);
    try {
      const r = await fetch(detailed ? "/api/overview" : "/api/health",
        {cache: "no-store", signal: controller.signal});
      const data = await r.json();
      if (!r.ok || data.stale || !data.checked_at || !Array.isArray(data.alerts)) return offline();
      if (data.checked_at !== previous) {
        previous = data.checked_at;
        unchangedSince = Date.now();
      } else if (Date.now() - unchangedSince > 35000) return offline();
      last = data.checked_at;
      const caution = document.querySelector("[data-view-caution]");
      if (caution) caution.hidden = data.profile !== "shelf" && !data.model_set;
      const n = data.alerts.length;
      count.hidden = !n;
      count.textContent = n;
      count.setAttribute("aria-label", n + " open alerts");
      const critical = data.alerts.find(e => e.severity === "critical");
      count.classList.toggle("urgent", !!critical);
      const visible = critical || data.alerts.find(e => ["camera", "camera_window", "space", "forecast", "tripwire"].includes(e.code));
      if (visible && !document.getElementById("alerts")) {
        show(visible.title + (n > 1 ? " · " + n + " open alerts" : "") + " · Review", !!critical);
      } else if (!data.history_ok) {
        show("Alert history unavailable. Check Alerts & email.", true);
      } else if (data.email === "error") {
        show("Team email setup needs attention. Check Alerts & email.", true);
      } else if (data.mail_problem && data.email === "enabled" && !document.getElementById("alerts")) {
        show("Email delivery needs checking. Review Alerts & email.", true);
      } else {
        show("");
      }
      window.rigRefresh?.(data);
    } catch (error) {
      offline();
    } finally {
      clearTimeout(timeout);
      busy = false;
      timer = setTimeout(poll, 10000);
    }
  }
  window.refreshRig = poll;
  window.addEventListener("offline", offline);
  window.addEventListener("online", poll);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      if (Date.now() - unchangedSince > 35000) offline();
      poll();
    }
  });
  poll();
})();
