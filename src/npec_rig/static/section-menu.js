// One set of links, including the live alert counter. Leave the full list available
// if scripts are disabled or this browser cannot open a native modal dialog.
(() => {
  const menu = document.getElementById("section-menu");
  if (!menu || !menu.showModal) return;
  const toggle = document.getElementById("section-toggle");
  const rail = toggle.parentElement;
  const links = document.getElementById("rail-links");
  const overview = links.querySelector('[href="/overview"]');
  const current = links.querySelector('[aria-current="page"]') || overview;
  const shortcut = current === overview ? links.querySelector('[href="/gallery"]') : current;
  const narrow = matchMedia("(max-width: 700px)");
  shortcut.classList.add("rail-shortcut");

  toggle.addEventListener("click", () => {
    if (!narrow.matches || menu.open) return;
    rail.style.minHeight = rail.offsetHeight + "px";
    menu.append(links);
    toggle.setAttribute("aria-expanded", "true");
    menu.showModal();
    current.focus();
  });
  function restore() {
    // close events are queued. A rapid Escape, Enter can already have opened
    // the dialog again before the previous close event arrives.
    if (menu.open || links.parentElement !== menu) return;
    rail.insertBefore(links, toggle);
    rail.style.removeProperty("min-height");
    toggle.setAttribute("aria-expanded", "false");
    (narrow.matches ? toggle : current).focus({preventScroll: true});
  }
  function dismiss() {
    if (menu.open) menu.close();
    restore();
  }
  document.getElementById("section-close").addEventListener("click", dismiss);
  menu.addEventListener("click", (event) => {
    if (event.target === menu) dismiss();  // tapped the backdrop
  });
  menu.addEventListener("cancel", (event) => {
    event.preventDefault();
    dismiss();  // Escape or the device's Back action
  });
  menu.addEventListener("close", restore);
  narrow.addEventListener("change", () => {
    if (!narrow.matches) dismiss();
  });
  window.addEventListener("pagehide", dismiss);
  rail.classList.add("sections-ready");
})();
