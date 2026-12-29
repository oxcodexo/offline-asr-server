// Minimal progressive enhancements for the server-rendered admin UI.
// No inline handlers are used so a strict CSP (script-src 'self') applies.
document.addEventListener("click", async (event) => {
  const target = event.target;
  if (!(target instanceof HTMLElement)) return;
  const copyId = target.getAttribute("data-copy");
  if (copyId) {
    const source = document.getElementById(copyId);
    if (source && navigator.clipboard) {
      try {
        await navigator.clipboard.writeText(source.textContent || "");
        const original = target.textContent;
        target.textContent = "Copied";
        setTimeout(() => { target.textContent = original; }, 1500);
      } catch (_err) {
        // Clipboard may be unavailable over plain HTTP; the value stays selectable.
      }
    }
    return;
  }
});

document.addEventListener("submit", (event) => {
  const form = event.target;
  if (!(form instanceof HTMLFormElement)) return;
  const submitter = event.submitter;
  const message =
    submitter instanceof HTMLElement ? submitter.getAttribute("data-confirm") : null;
  if (message && !window.confirm(message)) {
    event.preventDefault();
  }
});
