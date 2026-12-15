/* Only display published observations. No device control, image analysis or email here. */
(() => {
  const el = key => document.querySelector("[data-" + key + "]");
  const text = (key, value) => {
    if (el(key).textContent !== value) el(key).textContent = value;
  };
  const full = new Intl.DateTimeFormat([], {day:"numeric", month:"short", hour:"2-digit",
    minute:"2-digit", second:"2-digit", timeZoneName:"short", hourCycle:"h23"});
  const clock = new Intl.DateTimeFormat([], {hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"});
  const date = new Intl.DateTimeFormat([], {day:"numeric", month:"short", timeZoneName:undefined});
  const time = iso => Number.isFinite(Date.parse(iso)) ? full.format(new Date(iso)) : "Time unavailable";
  const when = (key, at) => {
    text(key, at ? clock.format(new Date(at)) : "—");
    text(key + "-date", at ? date.format(new Date(at)) : "");
  };
  const camera = {opening:"Opening", ok:"Connected", restarting:"Restarting", no_camera:"No camera",
    failed_to_reopen:"Unavailable"};
  const results = {accepted:"Accepted", retry:"Retry pending", failed:"Delivery failed",
    uncertain:"Unconfirmed", sending:"Sending", waiting:"Waiting"};
  const profile = {table:"Single table", shelf:"Shelf view", unspecified:"View unassigned"};
  const active = document.getElementById("overview");
  let rendered = "";

  function overview(s) {
    const scheduled = s.mode === "scheduled", idle = s.mode === "idle";
    text("profile", [profile[s.profile], s.view].filter(Boolean).join(" · "));
    el("demo").hidden = !s.demo;
    text("name", idle ? "No experiment running" : s.experiment);
    const mins = s.interval_s / 60;
    const every = mins === 1 ? "every minute" : Number.isInteger(mins) ? "every " + mins + " min" : "every " + s.interval_s + " s";
    text("mode", scheduled ? "Scheduled " + every : idle ? "Check the setup before starting a run." : "Manual only · No scheduled photos");
    el("start").hidden = scheduled;
    text("last-title", scheduled ? "Last scheduled" : "Last saved");
    when("last", scheduled ? s.last_scheduled_at : s.last_saved_at);
    when("next", s.next_due_at);
    el("strip-box").hidden = !scheduled;
    el("strip").replaceChildren(...s.slots.map(slot => {
      const bar = document.createElement("span");
      bar.className = slot;
      bar.title = slot;
      bar.textContent = ({missed:"×", overdue:"?", incomplete:"!", saving:"…"})[slot] || "";
      return bar;
    }));
    const saved = s.slots.filter(v => v === "saved").length;
    const labels = [saved + " of " + s.slots.length + " saved"];
    if (s.missed_slots) labels.push(s.missed_slots + " missed");
    if (s.pending_slots) labels.push(s.pending_slots + " unconfirmed");
    if (s.slots.includes("saving")) labels.push("In progress");
    text("slots", s.slots.length ? "Recent slots · " + labels.join(" · ") : "Waiting for the first scheduled photo");
    text("camera", s.demo ? "Practice" : camera[s.camera] || "Unknown");
    text("camera-detail", s.demo ? "No live camera" : s.camera === "ok" ? "Rig connected" : "See alerts");
    text("ids", s.tray_ids_seen == null ? "—" : s.tray_ids_seen + " unique");
    const photo = s.photo;
    text("read", photo.duplicates?.length ? "Repeated ID" : photo.tag_only ? photo.tag_only + " without outline" : photo.exclusion ||
      (photo.status === "read" ? "Latest photo" : photo.status || (photo.taken_at ? "Reading…" : "No photo yet")));
    text("free", (s.disk.free_bytes / 1e9).toFixed(1) + " GB free");
    const days = s.disk.days_left;
    text("rate", s.disk.split_volumes ? "Tightest drive · Check all" :
      s.disk.building_rate ? "First day · Watch free space" : days == null ? "No estimate" : days > 365 ? "Over a year at this rate" :
      (days < 1 ? "Under one day" : "About " + Math.round(days) + " days") + " at this rate");
    const img = document.querySelector(".photo-preview img");
    if (img.getAttribute("src") !== s.thumbnail || (s.thumbnail && img.hidden && img.complete)) {
      img.hidden = true;
      el("blank").hidden = false;
      if (s.thumbnail) {
        text("blank-text", "Loading photo…");
        img.onload = () => { img.hidden = false; el("blank").hidden = true; };
        img.onerror = () => { img.hidden = true; el("blank").hidden = false; text("blank-text", "Preview unavailable"); };
        img.src = s.thumbnail;
      } else {
        img.removeAttribute("src");
      }
    }
    if (!s.thumbnail) text("blank-text", photo.taken_at ? "Incomplete photo" : "No photo yet");
    const origin = {manual:"Manual photo", scheduled:"Scheduled photo", previous:"Earlier schedule",
      pending:"Schedule link unconfirmed"}[photo.origin] || "Source unconfirmed";
    text("photo-time", photo.taken_at ? origin + " · " + time(photo.taken_at) : "Open Capture");
    let caution = "";
    if (s.profile === "shelf" || s.model_set) {
      caution = "Photo and ID review only. Wide-angle correction is not applied. Dark trays may have no outline or area.";
    } else if (s.profile === "unspecified") {
      caution = "Confirm which view this rig covers. Wide-angle shelf photos need separate checks. No shelf area validation is implied.";
    }
    text("limits", caution);
    el("limits").hidden = !caution;
    const top = s.alerts[0];
    el("attention").hidden = !top;
    if (top) {
      el("attention").querySelector("span").textContent = top.title + " · " + top.action;
      el("attention").classList.toggle("critical", top.severity === "critical");
    }
    text("check", s.tripwire ? "Manual health check · " + s.tripwire.verdict + " · " + time(s.tripwire.at)
      : "No manual health check recorded here. Open Setup → Health check to check the corner tags.");
  }

  function node(tag, value) {
    const n = document.createElement(tag);
    if (value) n.textContent = value;
    return n;
  }
  async function mark(button, id) {
    button.disabled = true;
    try {
      const res = await fetch("/api/alerts/" + encodeURIComponent(id) + "/ack",
        {method:"POST", headers:{"X-NPEC-Action":"ack"}, signal:AbortSignal.timeout(6500)});
      if (!res.ok) throw new Error();
      text("ack-result", "Marked seen. Alert and email rules remain active.");
    } catch (error) {
      text("ack-result", "Could not mark seen. Check the latest status.");
      button.disabled = false;
    }
    window.refreshRig();
  }
  function alerts(s) {
    text("email", ({off:"Off", enabled:"Enabled", error:"Check setup"})[s.email]);
    text("result", s.delivery.status ? results[s.delivery.status] + " · " + time(s.delivery.at) : "No messages yet");
    text("history-error", s.history_error || "");
    el("history-error").hidden = !s.history_error;
    text("heading", s.alerts.length ? "Open alerts (" + s.alerts.length + ")" : "No open alerts");
    const key = JSON.stringify([s.alerts, s.history, s.email]);
    if (key === rendered) return;
    rendered = key;
    el("active").replaceChildren(...s.alerts.map(event => {
      const panel = node("article"), body = node("div");
      const critical = event.severity === "critical";
      panel.className = "case" + (critical ? " critical" : "");
      body.append(node("strong", (critical ? "Urgent · " : "Check · ") + event.title),
        node("p", (event.missing?.length ? "IDs " + event.missing.join(", ") + ". " : "") + event.action), node("small", "Since " + time(event.since) +
        (event.ack_at ? " · Seen " + time(event.ack_at) : "") +
        (event.watch_since ? " · Stable since " + time(event.watch_since)
          : critical && s.email === "enabled" ? " · Email " + results[event.mail] : " · Dashboard only")));
      panel.append(body);
      if (!event.ack_at) {
        const button = node("button", "Mark seen");
        button.className = "btn hit";
        button.addEventListener("click", () => mark(button, event.id));
        panel.append(button);
      }
      return panel;
    }));
    el("history").replaceChildren(...s.history.map(e => {
      const row = node("div");
      row.className = "history-row";
      row.append(node("strong", e.title), node("span", (e.end === "ended" ? "Schedule ended" : "Cleared") +
        " · " + time(e.until)));
      return row;
    }));
    if (!s.history.length) text("history", "No closed alerts recorded.");
  }
  window.rigRefresh = s => {
    if (active) overview(s); else alerts(s);
    if (el("recent")) el("recent").hidden = false;
    el("unavailable").hidden = true;
    el("observation").hidden = false;
    text("checked", "Checked " + time(s.checked_at));
    if (el("count")) {
      text("count", String(s.alerts.length));
      el("count").hidden = !s.alerts.length;
    }
  };
  window.rigOffline = last => {
    if (el("count")) el("count").hidden = true;
    el("observation").hidden = true;
    if (el("recent")) el("recent").hidden = true;
    el("unavailable").hidden = false;
    text("unavailable", "No current rig data. Check the network and confirm the rig address. This page will reconnect automatically.");
    text("checked", last ? "Last check " + time(last) : "Waiting for rig");
  };
})();
