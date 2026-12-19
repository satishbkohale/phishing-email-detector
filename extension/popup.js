/**
 * PhishGuard Popup Script (popup.js).
 *
 * Delegates all API calls to background.js via chrome.runtime.sendMessage.
 */

const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const enableToggle = document.getElementById("enable-toggle");
const toggleHint = document.getElementById("toggle-hint");
const currentResultBox = document.getElementById("current-result");
const manualInput = document.getElementById("manual-input");
const manualScanBtn = document.getElementById("manual-scan-btn");
const manualResultBox = document.getElementById("manual-result");

/**
 * Render a prediction/status object safely using textContent (no innerHTML).
 */
function renderResultBox(container, result, emptyMessage) {
  container.replaceChildren();
  container.className = "result-box";

  if (!result || result.status === "none") {
    container.classList.add("result-box--muted");
    container.textContent = emptyMessage;
    return;
  }

  if (result.status === "disabled") {
    container.classList.add("result-box--muted");
    container.textContent = "Scanning is currently paused.";
    return;
  }

  if (result.status === "offline") {
    container.classList.add("result-box--offline");
    container.textContent = "Scanner offline — run uvicorn backend.main:app --port 8000";
    return;
  }

  if (result.status === "empty") {
    container.classList.add("result-box--muted");
    container.textContent = result.error || "Please enter some email text to scan.";
    return;
  }

  const title = document.createElement("div");
  title.className = "result-title";

  if (result.label === "phishing") {
    container.classList.add("result-box--phishing");
    const pct = Math.round(result.phishing_probability * 100);
    title.textContent = `\u26A0 Likely phishing (${pct}%)`;
    container.appendChild(title);

    if (Array.isArray(result.top_terms) && result.top_terms.length > 0) {
      const chips = document.createElement("div");
      chips.className = "term-chips";
      result.top_terms.forEach((term) => {
        const chip = document.createElement("span");
        chip.className = "term-chip";
        chip.textContent = term;
        chips.appendChild(chip);
      });
      container.appendChild(chips);
    }
  } else {
    container.classList.add("result-box--safe");
    const safePct = Math.round((1 - result.phishing_probability) * 100);
    title.textContent = `\u2713 Looks safe (${safePct}%)`;
    container.appendChild(title);
  }
}

/**
 * Update API online/offline indicator by querying GET /health via background.js.
 */
function refreshHealthStatus() {
  statusDot.className = "status-dot status-dot--checking";
  statusText.textContent = "Checking...";

  chrome.runtime.sendMessage({ type: "CHECK_HEALTH" }, (response) => {
    if (chrome.runtime.lastError || !response || !response.online) {
      statusDot.className = "status-dot status-dot--offline";
      statusText.textContent = "Offline";
      return;
    }
    statusDot.className = "status-dot status-dot--online";
    statusText.textContent = "API Online";
  });
}

/**
 * Display the latest scan result for the currently active Gmail tab.
 */
function loadCurrentTabResult() {
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const activeTab = tabs && tabs[0];
    if (!activeTab) {
      renderResultBox(currentResultBox, null, "Open an email in Gmail to view its scan result.");
      return;
    }

    chrome.runtime.sendMessage(
      { type: "GET_TAB_RESULT", tabId: activeTab.id },
      (response) => {
        if (chrome.runtime.lastError) {
          renderResultBox(currentResultBox, null, "Open an email in Gmail to view its scan result.");
          return;
        }
        renderResultBox(
          currentResultBox,
          response,
          "Open an email in Gmail to view its scan result."
        );
      }
    );
  });
}

/**
 * Sync the toggle UI hint with the stored enabled state.
 */
function updateToggleHint(enabled) {
  toggleHint.textContent = enabled ? "Scanning opened emails" : "Scanning paused";
}

enableToggle.addEventListener("change", () => {
  const enabled = enableToggle.checked;
  updateToggleHint(enabled);
  chrome.storage.local.set({ enabled }, () => {
    if (!enabled) {
      renderResultBox(currentResultBox, { status: "disabled" });
    } else {
      loadCurrentTabResult();
    }
  });
});

manualScanBtn.addEventListener("click", () => {
  const text = manualInput.value.trim();
  if (!text) {
    renderResultBox(manualResultBox, { status: "empty", error: "Paste email text first." });
    return;
  }

  manualScanBtn.disabled = true;
  manualScanBtn.textContent = "Checking...";

  chrome.runtime.sendMessage({ type: "MANUAL_SCAN", text }, (response) => {
    manualScanBtn.disabled = false;
    manualScanBtn.textContent = "Check Email";

    if (chrome.runtime.lastError || !response) {
      renderResultBox(manualResultBox, { status: "offline" });
      return;
    }
    renderResultBox(manualResultBox, response, "No result.");
  });
});

// Initialize popup state on open.
chrome.storage.local.get({ enabled: true }, (stored) => {
  const enabled = Boolean(stored.enabled);
  enableToggle.checked = enabled;
  updateToggleHint(enabled);
  if (enabled) {
    loadCurrentTabResult();
  } else {
    renderResultBox(currentResultBox, { status: "disabled" });
  }
});

refreshHealthStatus();

// Subtle Easter egg: click the PhishGuard brand header 5 times to show creator credit.
const brandEl = document.querySelector(".brand");
let brandClicks = 0;
if (brandEl) {
  brandEl.addEventListener("click", () => {
    brandClicks += 1;
    if (brandClicks >= 5) {
      brandClicks = 0;
      toggleHint.textContent = "Developed by Satish Kohale";
    }
  });
}
