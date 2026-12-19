/**
 * PhishGuard Manifest V3 Service Worker (background.js).
 *
 * This is the ONLY script allowed to call the local Python FastAPI server.
 * It handles:
 *   - GET /health status checks for the popup
 *   - POST /predict calls for Gmail emails and manual popup text checks
 *   - Caching results by Gmail message ID so the same email is never scanned twice
 *   - Graceful offline/error handling ("Scanner offline")
 */

const API_BASE_URL = "http://127.0.0.1:8000";
const PREDICT_TIMEOUT_MS = 5000;
const HEALTH_TIMEOUT_MS = 2500;
const MAX_CACHE_ENTRIES = 200;

// In-memory cache: Gmail messageId -> prediction result (never stores email text).
const messageCache = new Map();

// Latest scan summary per browser tab ID for quick popup display.
const tabResults = new Map();

/**
 * Fetch wrapper with an AbortController timeout so dead local ports fail fast.
 */
async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timerId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timerId);
  }
}

/**
 * Read the user's on/off toggle from chrome.storage.local (defaults to true).
 */
async function isScannerEnabled() {
  const stored = await chrome.storage.local.get({ enabled: true });
  return Boolean(stored.enabled);
}

/**
 * Store a prediction in the bounded in-memory Map (evicts oldest key first).
 */
function setCacheEntry(messageId, result) {
  if (!messageId) return;
  if (messageCache.has(messageId)) {
    messageCache.delete(messageId);
  } else if (messageCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = messageCache.keys().next().value;
    messageCache.delete(oldestKey);
  }
  messageCache.set(messageId, result);
}

/**
 * Call GET /health to drive the popup's API status indicator.
 */
async function checkApiHealth() {
  try {
    const response = await fetchWithTimeout(
      `${API_BASE_URL}/health`,
      { method: "GET" },
      HEALTH_TIMEOUT_MS
    );
    if (!response.ok) {
      return { online: false };
    }
    const data = await response.json();
    return { online: data.status === "ok" };
  } catch {
    return { online: false };
  }
}

/**
 * Call POST /predict with email content and normalize error states gracefully.
 */
async function callPredictApi({ subject, body, sender }) {
  try {
    const response = await fetchWithTimeout(
      `${API_BASE_URL}/predict`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          subject: String(subject || ""),
          body: String(body || "").slice(0, 20000),
          sender: sender ? String(sender) : null,
        }),
      },
      PREDICT_TIMEOUT_MS
    );

    if (response.status === 422) {
      return { status: "empty", error: "No analyzable text found." };
    }

    if (!response.ok) {
      return { status: "offline", error: "Scanner offline" };
    }

    const data = await response.json();
    return {
      status: "ok",
      label: data.label,
      phishing_probability: data.phishing_probability,
      top_terms: Array.isArray(data.top_terms) ? data.top_terms : [],
      model_version: data.model_version,
    };
  } catch {
    return { status: "offline", error: "Scanner offline" };
  }
}

/**
 * Handle automatic Gmail scans triggered by content.js.
 */
async function handleScanEmail(payload, tabId) {
  const enabled = await isScannerEnabled();
  if (!enabled) {
    const disabledResult = { status: "disabled" };
    if (tabId !== undefined) tabResults.set(tabId, disabledResult);
    return disabledResult;
  }

  const { messageId, subject, body, sender } = payload || {};

  // Return cached prediction immediately so Gmail never re-scans the same message.
  if (messageId && messageCache.has(messageId)) {
    const cached = messageCache.get(messageId);
    if (tabId !== undefined) tabResults.set(tabId, cached);
    return cached;
  }

  const result = await callPredictApi({ subject, body, sender });

  // Cache only definitive model verdicts; offline errors should retry next time.
  if (result.status === "ok" && messageId) {
    setCacheEntry(messageId, result);
  }

  if (tabId !== undefined) {
    tabResults.set(tabId, result);
  }

  return result;
}

/**
 * Clean up per-tab status when a browser tab closes.
 */
chrome.tabs.onRemoved.addListener((tabId) => {
  tabResults.delete(tabId);
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  const tabId = sender.tab ? sender.tab.id : undefined;

  if (!message || typeof message.type !== "string") {
    return false;
  }

  if (message.type === "CHECK_HEALTH") {
    checkApiHealth().then(sendResponse);
    return true;
  }

  if (message.type === "SCAN_EMAIL") {
    handleScanEmail(message.payload, tabId).then(sendResponse);
    return true;
  }

  if (message.type === "MANUAL_SCAN") {
    callPredictApi({
      subject: "",
      body: message.text || "",
      sender: null,
    }).then(sendResponse);
    return true;
  }

  if (message.type === "GET_TAB_RESULT") {
    const targetTabId = message.tabId;
    const cached = targetTabId !== undefined ? tabResults.get(targetTabId) : undefined;
    sendResponse(cached || { status: "none" });
    return false;
  }

  return false;
});
