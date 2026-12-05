/* Small stateless DOM side-effect helpers. */

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(20px)';
    toast.style.transition = 'all .3s ease';
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

function downloadBlob(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

let chartsUnavailableWarned = false;

/** True when Chart.js loaded (it comes from a CDN, so it is missing offline). */
function chartsAvailable() {
  if (typeof Chart !== 'undefined') return true;
  if (!chartsUnavailableWarned) {
    console.warn('Chart.js is not loaded (offline?); charts are skipped.');
    chartsUnavailableWarned = true;
  }
  return false;
}
