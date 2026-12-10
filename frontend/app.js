// The API URL is public configuration; keep all API secrets on the backend.
const API_BASE = window.RAG_API_BASE || "http://localhost:8000";

// Cycle through the local vehicle photos every three seconds.
const backgroundSlides = [...document.querySelectorAll(".background-slide")];
backgroundSlides.forEach((slide) => {
  const image = new Image();
  image.src = slide.dataset.background;
  slide.style.backgroundImage = `url("${slide.dataset.background}")`;
});
let backgroundIndex = 0;
setInterval(() => {
  backgroundSlides[backgroundIndex].classList.remove("active");
  backgroundIndex = (backgroundIndex + 1) % backgroundSlides.length;
  backgroundSlides[backgroundIndex].classList.add("active");
}, 3000);

const form = document.getElementById("chat-form");
const input = document.getElementById("message-input");
const sendButton = document.getElementById("send-button");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const appShell = document.querySelector(".app-shell");
const catalogueGrid = document.getElementById("catalogue-grid");
const catalogueCount = document.getElementById("catalogue-count");
const connectionLabel = document.getElementById("connection-label");
let busy = false;

function setConnection(status, label) {
  const dot = document.querySelector(".sidebar-footer .status-dot");
  dot.classList.remove("ready", "error");
  if (status === "ready") dot.classList.add("ready");
  if (status === "error") dot.classList.add("error");
  connectionLabel.textContent = label;
}

async function checkHealth() {
  try {
    const response = await fetch(`${API_BASE}/api/health`);
    const health = await response.json();
    if (response.ok && health.status === "ready") {
      setConnection("ready", `Connected · ${health.versions_loaded} versions`);
    } else {
      setConnection("error", "RAG backend needs attention");
    }
  } catch {
    setConnection("error", "Backend not reachable");
  }
}

function addMessage(role, text, sources = [], isError = false) {
  welcome.hidden = true;
  const article = document.createElement("article");
  article.className = `message ${role === "user" ? "user-message" : "assistant-message"}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "YOU" : "✳";
  avatar.setAttribute("aria-hidden", "true");

  const body = document.createElement("div");
  body.className = "message-body";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "Mercedes-Benz Assistant";

  const content = document.createElement("div");
  content.className = `message-text${isError ? " error-text" : ""}`;
  content.textContent = text;
  body.append(label, content);

  if (role === "assistant" && sources.length) {
    const sourceList = document.createElement("div");
    sourceList.className = "source-list";
    for (const source of sources) {
      if (!source.fiche_url) continue;
      const link = document.createElement("a");
      link.className = "source-link";
      link.href = source.fiche_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = `↗ ${[source.model_name, source.version_name].filter(Boolean).join(" ")} fiche`;
      sourceList.append(link);
    }
    if (sourceList.childElementCount) body.append(sourceList);
  }

  if (role === "user") article.append(body, avatar);
  else article.append(avatar, body);
  messages.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return article;
}

function addTyping() {
  const article = document.createElement("article");
  article.className = "message assistant-message";
  article.id = "typing-indicator";
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = "✳";
  const body = document.createElement("div");
  body.className = "message-body";
  body.innerHTML = '<div class="message-label">Mercedes-Benz Assistant</div><span class="typing" aria-label="Assistant is responding"><i></i><i></i><i></i></span>';
  article.append(avatar, body);
  messages.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function sendMessage(message) {
  const question = message.trim();
  if (!question || busy) return;
  addMessage("user", question);
  input.value = "";
  input.style.height = "auto";
  busy = true;
  sendButton.disabled = true;
  addTyping();

  try {
    const response = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, top_k: 5 }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof payload.detail === "string" ? payload.detail : "The chat service returned an error.";
      throw new Error(detail);
    }
    document.getElementById("typing-indicator")?.remove();
    addMessage("assistant", payload.answer || "I couldn’t find an answer in the vehicle data.", payload.sources || []);
  } catch (error) {
    document.getElementById("typing-indicator")?.remove();
    addMessage("assistant", `${error.message} Check that the backend is running at ${API_BASE}.`, [], true);
  } finally {
    busy = false;
    sendButton.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(input.value);
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});

function clearConversation() {
  messages.replaceChildren();
  welcome.hidden = false;
  input.focus();
}

function displayName(value) {
  const acronyms = new Set(["gla", "glb", "glc", "gle", "gls", "eqe", "eqs", "cla", "cle", "amg", "suv"]);
  return String(value || "").split(/\s+/).map((part) => {
    const key = part.toLowerCase();
    if (acronyms.has(key)) return key.toUpperCase();
    if (/^\d/.test(part)) return part.toUpperCase();
    return part.charAt(0).toUpperCase() + part.slice(1);
  }).join(" ");
}

function createModelCard(model) {
  const card = document.createElement("article");
  card.className = "model-card";
  card.modelData = model;
  card.tabIndex = 0;
  card.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && !event.target.closest("button, a")) {
      event.preventDefault();
      showModelDetails(model);
    }
  });

  const imageBox = document.createElement("div");
  imageBox.className = "model-card-image";
  if (model.image_url) {
    const image = document.createElement("img");
    image.src = model.image_url;
    image.alt = `${displayName(model.model_name)} Mercedes-Benz`;
    image.loading = "lazy";
    image.onerror = () => image.remove();
    imageBox.append(image);
  }

  const content = document.createElement("div");
  content.className = "model-card-content";
  const title = document.createElement("h3");
  title.textContent = displayName(model.model_name);
  const price = document.createElement("p");
  price.className = "model-price";
  const priceLabel = document.createElement("small");
  priceLabel.textContent = "À PARTIR DE";
  const priceValue = document.createElement("strong");
  priceValue.textContent = `${Number(model.price_dt).toLocaleString("fr-TN")} DT`;
  price.append(priceLabel, priceValue);
  const detailsButton = document.createElement("button");
  detailsButton.className = "model-details-button";
  detailsButton.type = "button";
  detailsButton.textContent = "View versions & prices →";
  detailsButton.addEventListener("click", () => showModelDetails(model));
  const askButton = document.createElement("button");
  askButton.className = "model-ask-button";
  askButton.type = "button";
  askButton.textContent = "Ask about this model →";
  askButton.addEventListener("click", () => {
    openChat();
    sendMessage(`Tell me about the Mercedes-Benz ${displayName(model.model_name)}: versions, equipment and specifications.`);
  });

  content.append(title, price, detailsButton, askButton);
  card.append(imageBox, content);
  return card;
}

const modelDialog = document.getElementById("model-dialog");

catalogueGrid.addEventListener("click", (event) => {
  const card = event.target.closest(".model-card");
  if (card && !event.target.closest("button, a")) showModelDetails(card.modelData);
});

function showModelDetails(model) {
  const title = document.getElementById("model-dialog-title");
  const imageBox = document.getElementById("model-dialog-image");
  const versionList = document.getElementById("model-dialog-versions");
  title.textContent = displayName(model.model_name);
  imageBox.replaceChildren();
  if (model.image_url) {
    const image = document.createElement("img");
    image.src = model.image_url;
    image.alt = `${displayName(model.model_name)} Mercedes-Benz`;
    image.loading = "eager";
    image.decoding = "async";
    image.style.objectFit = "contain";
    image.style.objectPosition = "center";
    image.style.width = "100%";
    image.style.height = "100%";
    image.onerror = () => image.remove();
    imageBox.append(image);
  } else {
    const missing = document.createElement("p");
    missing.className = "model-dialog-empty";
    missing.textContent = "No picture is available for this model.";
    imageBox.append(missing);
  }
  versionList.replaceChildren();
  const versions = model.versions || [];
  if (!versions.length) {
    const empty = document.createElement("p");
    empty.className = "model-dialog-empty";
    empty.textContent = "No version details are currently available for this model.";
    versionList.append(empty);
  }
  versions.forEach((version) => {
    const row = document.createElement("div");
    row.className = "model-dialog-version";
    const name = document.createElement(version.fiche_url ? "a" : "span");
    name.textContent = displayName(version.version_name);
    if (version.fiche_url) {
      name.href = version.fiche_url;
      name.target = "_blank";
      name.rel = "noopener noreferrer";
      name.title = "Open technical fiche";
    }
    const price = document.createElement("strong");
    const amount = Number(version.price_dt);
    price.textContent = Number.isFinite(amount) && amount > 0 ? `${amount.toLocaleString("fr-TN")} DT` : "Price not listed";
    row.append(name, price);
    versionList.append(row);
  });
  if (!modelDialog.open) modelDialog.showModal();
  document.getElementById("model-dialog-close").focus();
}

function closeModelDetails() {
  if (modelDialog.open) modelDialog.close();
}

async function loadCatalogue() {
  catalogueGrid.replaceChildren();
  catalogueCount.textContent = "Loading catalogue…";
  try {
    const response = await fetch(`${API_BASE}/api/models`);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || "Could not load the model catalogue.");
    catalogueCount.textContent = `${payload.model_count} Mercedes-Benz models available`;
    payload.models.forEach((model) => catalogueGrid.append(createModelCard(model)));
  } catch (error) {
    catalogueCount.textContent = "Catalogue unavailable";
    const message = document.createElement("div");
    message.className = "catalogue-error";
    const reason = error instanceof TypeError
      ? "The browser could not reach the API. Check that the backend is running and that this page is served from localhost."
      : error.message;
    message.textContent = `${reason} API: ${API_BASE}`;
    catalogueGrid.append(message);
  }
}

function openChat() {
  appShell.classList.remove("landing-active", "catalogue-active");
  input.focus();
}

function openCatalogue() {
  appShell.classList.remove("landing-active");
  appShell.classList.add("catalogue-active");
  loadCatalogue();
}

document.getElementById("new-chat").addEventListener("click", clearConversation);
document.getElementById("clear-chat").addEventListener("click", clearConversation);
document.getElementById("start-chat").addEventListener("click", openChat);
document.getElementById("open-catalogue").addEventListener("click", openCatalogue);
document.getElementById("back-to-home").addEventListener("click", () => {
  appShell.classList.remove("catalogue-active");
  appShell.classList.add("landing-active");
});
document.getElementById("catalogue-chat").addEventListener("click", openChat);
document.getElementById("model-dialog-close").addEventListener("click", closeModelDetails);
modelDialog.addEventListener("click", (event) => {
  const rect = modelDialog.getBoundingClientRect();
  const outside = event.clientX < rect.left || event.clientX > rect.right ||
    event.clientY < rect.top || event.clientY > rect.bottom;
  if (outside) closeModelDetails();
});

document.querySelectorAll(".nav-item").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    if (button.dataset.prompt) sendMessage(button.dataset.prompt);
  });
});

checkHealth();
setInterval(checkHealth, 30000);
