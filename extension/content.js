/**
 * PhishGuard Gmail Content Script (content.js).
 *
 * Watches Gmail's single-page-app DOM for newly opened emails, extracts the
 * subject, sender, and body text, asks background.js to classify it, and
 * injects a dismissible warning or safe banner above the message body.
 *
 * Note: Gmail updates its minified class names periodically. All Gmail DOM
 * selectors live in GMAIL_SELECTORS below so updates take one small edit.
 */

const GMAIL_SELECTORS = {
  // Container element wrapping an individual expanded message inside a thread.
  messageContainer: "div[data-message-id], div.adn.ads",
  // Thread subject heading displayed at the top of an opened conversation.
  subject: "h2.hP",
  // Sender span; Gmail puts the raw email address in the `email` attribute.
  sender: "span.gD[email], span.gD",
  // Main HTML body container of an expanded message.
  body: "div.a3s.aiL, div.a3s",
  // Attribute names Gmail uses for stable per-message IDs.
  messageIdAttr: "data-legacy-message-id",
  fallbackMessageIdAttr: "data-message-id",
};

const BANNER_CLASS = "phishguard-banner";
const SCAN_DEBOUNCE_MS = 300;
const MAX_BODY_CHARS = 20000;

// Track per-session UI state so banners are never duplicated or re-shown after dismiss.
const dismissedIds = new Set();
const inFlightIds = new Set();
const messageResults = new Map();

let scannerEnabled = true;
let debounceTimer = null;

/**
 * Determine a stable identifier for a Gmail message element.
 */
function getMessageId(msgEl, bodyEl, subject) {
  const legacyId = msgEl.getAttribute(GMAIL_SELECTORS.messageIdAttr);
  if (legacyId) return legacyId;

  const modernId = msgEl.getAttribute(GMAIL_SELECTORS.fallbackMessageIdAttr);
  if (modernId) return modernId;

  const childWithId = msgEl.querySelector(`[${GMAIL_SELECTORS.fallbackMessageIdAttr}]`);
  if (childWithId) {
    const id = childWithId.getAttribute(GMAIL_SELECTORS.fallbackMessageIdAttr);
    if (id) return id;
  }

  // Fallback key when Gmail omits message-id attributes in a preview pane.
  const snippet = (bodyEl.innerText || "").trim().slice(0, 80);
  return `hash:${window.location.hash}:${subject.slice(0, 40)}:${snippet}`;
}

/**
 * Extract subject, sender, and body text from an opened Gmail message node.
 */
function extractEmailData(msgEl) {
  const bodyEl = msgEl.querySelector(GMAIL_SELECTORS.body);
  if (!bodyEl) return null;

  const bodyText = (bodyEl.innerText || "").trim().slice(0, MAX_BODY_CHARS);
  if (!bodyText) return null;

  // Gmail renders the thread subject outside individual message containers.
  const subjectEl = document.querySelector(GMAIL_SELECTORS.subject);
  const subject = subjectEl ? (subjectEl.innerText || "").trim() : "";

  const senderEl = msgEl.querySelector(GMAIL_SELECTORS.sender);
  const sender = senderEl
    ? senderEl.getAttribute("email") || (senderEl.innerText || "").trim() || null
    : null;

  const messageId = getMessageId(msgEl, bodyEl, subject);

  return { messageId, subject, sender, body: bodyText, bodyEl };
}

/**
 * Remove all PhishGuard banners from the page (used when toggled off).
 */
function removeAllBanners() {
  document.querySelectorAll(`.${BANNER_CLASS}`).forEach((el) => el.remove());
}

/**
 * Build a banner DOM node safely using textContent (no innerHTML XSS risk).
 */
function buildBannerElement(messageId, result) {
  const banner = document.createElement("div");
  banner.className = BANNER_CLASS;
  banner.setAttribute("role", "alert");
  banner.dataset.phishguardId = messageId;

  const content = document.createElement("div");
  content.className = "phishguard-banner__content";

  const title = document.createElement("span");
  title.className = "phishguard-banner__title";

  if (result.status === "ok" && result.label === "phishing") {
    banner.classList.add("phishguard-banner--phishing");
    const pct = Math.round(result.phishing_probability * 100);
    title.textContent = `\u26A0 Likely phishing (${pct}%)`;
    content.appendChild(title);

    if (Array.isArray(result.top_terms) && result.top_terms.length > 0) {
      const termsWrap = document.createElement("span");
      termsWrap.className = "phishguard-banner__terms";

      const prefix = document.createElement("span");
      prefix.className = "phishguard-banner__terms-label";
      prefix.textContent = "Suspicious terms:";
      termsWrap.appendChild(prefix);

      result.top_terms.forEach((term) => {
        const chip = document.createElement("span");
        chip.className = "phishguard-banner__chip";
        chip.textContent = term;
        termsWrap.appendChild(chip);
      });

      content.appendChild(termsWrap);
    }
  } else if (result.status === "ok" && result.label === "safe") {
    banner.classList.add("phishguard-banner--safe");
    const safePct = Math.round((1 - result.phishing_probability) * 100);
    title.textContent = `\u2713 Looks safe (${safePct}%)`;
    content.appendChild(title);
  } else if (result.status === "offline") {
    banner.classList.add("phishguard-banner--offline");
    title.textContent = "Scanner offline — start the PhishGuard Python API on port 8000";
    content.appendChild(title);
  } else {
    return null;
  }

  const dismissBtn = document.createElement("button");
  dismissBtn.type = "button";
  dismissBtn.className = "phishguard-banner__dismiss";
  dismissBtn.title = "Dismiss warning";
  dismissBtn.setAttribute("aria-label", "Dismiss PhishGuard banner");
  dismissBtn.textContent = "\u00D7";
  dismissBtn.addEventListener("click", () => {
    dismissedIds.add(messageId);
    banner.remove();
  });

  banner.appendChild(content);
  banner.appendChild(dismissBtn);
  return banner;
}

/**
 * Inject or replace the PhishGuard banner directly above the email body.
 */
function renderBanner(bodyEl, messageId, result) {
  if (!scannerEnabled || dismissedIds.has(messageId)) return;

  const existing = bodyEl.parentElement
    ? bodyEl.parentElement.querySelector(`.${BANNER_CLASS}[data-phishguard-id="${CSS.escape(messageId)}"]`)
    : null;
  if (existing) return;

  const banner = buildBannerElement(messageId, result);
  if (!banner || !bodyEl.parentElement) return;

  bodyEl.parentElement.insertBefore(banner, bodyEl);
}

/**
 * Scan all currently visible expanded emails in the active Gmail thread.
 */
function scanVisibleMessages() {
  if (!scannerEnabled) {
    removeAllBanners();
    return;
  }

  const containers = document.querySelectorAll(GMAIL_SELECTORS.messageContainer);
  containers.forEach((msgEl) => {
    const email = extractEmailData(msgEl);
    if (!email) return;

    const { messageId, subject, sender, body, bodyEl } = email;
    if (dismissedIds.has(messageId)) return;

    if (messageResults.has(messageId)) {
      renderBanner(bodyEl, messageId, messageResults.get(messageId));
      return;
    }

    if (inFlightIds.has(messageId)) return;
    inFlightIds.add(messageId);

    chrome.runtime.sendMessage(
      {
        type: "SCAN_EMAIL",
        payload: { messageId, subject, body, sender },
      },
      (response) => {
        inFlightIds.delete(messageId);
        if (chrome.runtime.lastError || !response) return;

        if (response.status === "disabled") {
          removeAllBanners();
          return;
        }

        // Cache definitive verdicts locally in the tab; allow retrying offline calls.
        if (response.status === "ok") {
          messageResults.set(messageId, response);
        }

        renderBanner(bodyEl, messageId, response);
      }
    );
  });
}

/**
 * Debounce rapid DOM mutations produced while Gmail renders a thread.
 */
function scheduleScan() {
  if (debounceTimer) clearTimeout(debounceTimer);
  debounceTimer = setTimeout(scanVisibleMessages, SCAN_DEBOUNCE_MS);
}

// Keep in sync with the popup's on/off toggle immediately without reloading Gmail.
chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== "local" || !changes.enabled) return;
  scannerEnabled = Boolean(changes.enabled.newValue);
  if (scannerEnabled) {
    scheduleScan();
  } else {
    removeAllBanners();
  }
});

// Initialize toggle state, then start observing Gmail SPA navigation & DOM updates.
chrome.storage.local.get({ enabled: true }, (stored) => {
  scannerEnabled = Boolean(stored.enabled);

  // Gmail changes the URL hash when switching between inbox list and threads.
  window.addEventListener("hashchange", scheduleScan);

  const observer = new MutationObserver(scheduleScan);
  observer.observe(document.body, { childList: true, subtree: true });

  scheduleScan();
});
