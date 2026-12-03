"use strict";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const dropzoneEmpty = document.getElementById("dropzone-empty");
const previewStage = document.getElementById("preview-stage");
const previewImage = document.getElementById("preview-image");
const fileNameEl = document.getElementById("file-name");
const dimensionsEl = document.getElementById("image-dimensions");
const clearBtn = document.getElementById("clear-btn");
const topKSelect = document.getElementById("top-k-select");

const statusPill = document.getElementById("server-status");
const statusText = document.getElementById("server-status-text");
const modelSubtitle = document.getElementById("model-subtitle");
const latencyBadge = document.getElementById("latency-badge");
const errorBanner = document.getElementById("error-banner");
const errorMessage = document.getElementById("error-message");
const retryBtn = document.getElementById("retry-btn");

const resultsEmpty = document.getElementById("results-empty");
const resultsLoading = document.getElementById("results-loading");
const resultsContent = document.getElementById("results-content");
const topSpeciesName = document.getElementById("top-species-name");
const topConfidence = document.getElementById("top-confidence");
const topRawLabel = document.getElementById("top-raw-label");
const predictionsList = document.getElementById("predictions-list");

const speciesSearch = document.getElementById("species-search");
const speciesCount = document.getElementById("species-count");
const speciesGrid = document.getElementById("species-grid");

let currentFile = null;
let previewObjectUrl = null;
let allSpecies = [];

function setResultState(state) {
  resultsEmpty.hidden = state !== "empty";
  resultsLoading.hidden = state !== "loading";
  resultsContent.hidden = state !== "success";
}

function showError(message) {
  errorMessage.textContent = message;
  errorBanner.hidden = false;
  retryBtn.hidden = !currentFile;
}

function clearError() {
  errorBanner.hidden = true;
  errorMessage.textContent = "";
}

function setPreview(file) {
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  previewImage.src = previewObjectUrl;
  fileNameEl.textContent = file.name || "Pasted image";
  dimensionsEl.textContent = `${(file.size / 1024).toFixed(1)} KB`;
  dropzoneEmpty.hidden = true;
  previewStage.hidden = false;
  clearBtn.disabled = false;
}

function resetWorkspace() {
  currentFile = null;
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
  previewImage.removeAttribute("src");
  fileInput.value = "";
  previewStage.hidden = true;
  dropzoneEmpty.hidden = false;
  clearBtn.disabled = true;
  latencyBadge.hidden = true;
  clearError();
  setResultState("empty");
}

function renderPredictions(data) {
  const predictions = data.predictions || [];
  if (predictions.length === 0) {
    showError("Model returned no predictions.");
    setResultState("empty");
    return;
  }

  const best = predictions[0];
  topSpeciesName.textContent = best.formatted_label;
  topConfidence.textContent = `${(best.confidence * 100).toFixed(1)}%`;
  topRawLabel.textContent = `Class #${best.class_id} · ${best.label}`;

  const dims = data.image_size;
  if (dims && dims.width && dims.height) {
    dimensionsEl.textContent = `${dims.width}×${dims.height} px`;
  }
  latencyBadge.textContent = `${data.inference_ms.toFixed(1)} ms · ${data.device.toUpperCase()}`;
  latencyBadge.hidden = false;

  predictionsList.replaceChildren();
  predictions.forEach((item, index) => {
    const pct = item.confidence * 100;
    const li = document.createElement("li");
    li.className = "prediction-item";

    const row = document.createElement("div");
    row.className = "prediction-row";

    const labelSpan = document.createElement("span");
    labelSpan.className = "prediction-name";

    const rankSpan = document.createElement("span");
    rankSpan.className = "prediction-rank";
    rankSpan.textContent = `${index + 1}.`;
    labelSpan.append(rankSpan, document.createTextNode(item.formatted_label));

    const pctSpan = document.createElement("span");
    pctSpan.className = "prediction-pct";
    pctSpan.textContent = `${pct.toFixed(2)}%`;

    row.append(labelSpan, pctSpan);

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${Math.max(1.5, Math.min(100, pct)).toFixed(2)}%`;

    track.appendChild(fill);
    li.append(row, track);
    predictionsList.appendChild(li);
  });

  setResultState("success");
}

async function classifyFile(file) {
  currentFile = file;
  setPreview(file);
  clearError();
  setResultState("loading");

  const topK = topKSelect.value || "5";
  const formData = new FormData();
  formData.append("file", file, file.name || "upload.png");

  try {
    const response = await fetch(`/api/classify?top_k=${encodeURIComponent(topK)}`, {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || `Classification failed (${response.status})`);
    }
    renderPredictions(payload);
  } catch (err) {
    setResultState("empty");
    showError(err instanceof Error ? err.message : "Failed to classify image.");
  }
}

function handleSelectedFiles(files) {
  if (!files || files.length === 0) {
    return;
  }
  const [file] = files;
  if (file.type && !file.type.startsWith("image/")) {
    showError("Please select an image file (JPG, PNG, WEBP, BMP, etc.).");
    return;
  }
  classifyFile(file);
}

function renderSpeciesList(filterText) {
  const query = filterText.trim().toLowerCase();
  const matches = query
    ? allSpecies.filter(
        (item) =>
          item.formatted.toLowerCase().includes(query) ||
          item.raw.toLowerCase().includes(query)
      )
    : allSpecies;

  speciesCount.textContent = query
    ? `${matches.length} of ${allSpecies.length} matching species`
    : `${allSpecies.length} trained classes`;

  speciesGrid.replaceChildren();
  if (matches.length === 0) {
    const empty = document.createElement("div");
    empty.className = "species-empty";
    empty.textContent = `No species match "${filterText.trim()}".`;
    speciesGrid.appendChild(empty);
    return;
  }

  const fragment = document.createDocumentFragment();
  matches.forEach((item) => {
    const chip = document.createElement("div");
    chip.className = "species-chip";
    chip.title = item.raw;
    chip.textContent = item.formatted;
    fragment.appendChild(chip);
  });
  speciesGrid.appendChild(fragment);
}

async function loadInitialMetadata() {
  try {
    const [healthRes, speciesRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/species"),
    ]);
    if (!healthRes.ok) {
      throw new Error("Health check failed");
    }
    const health = await healthRes.json();
    statusPill.classList.add("ready");
    statusText.textContent = `Model ready · ${health.num_species} species · ${health.device.toUpperCase()}`;
    if (modelSubtitle) {
      modelSubtitle.textContent = `Local EfficientNet-B2 inference · ${health.num_species} bird species`;
    }

    if (speciesRes.ok) {
      const speciesData = await speciesRes.json();
      allSpecies = speciesData.species || [];
      renderSpeciesList("");
    }
  } catch {
    statusPill.classList.add("error");
    statusText.textContent = "Server disconnected";
  }
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", (event) => {
  handleSelectedFiles(event.target.files);
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("drag-active");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("drag-active");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("drag-active");
  handleSelectedFiles(event.dataTransfer?.files);
});

window.addEventListener("paste", (event) => {
  const items = event.clipboardData?.items;
  if (!items) {
    return;
  }
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        classifyFile(file);
        break;
      }
    }
  }
});

clearBtn.addEventListener("click", resetWorkspace);
retryBtn.addEventListener("click", () => {
  if (currentFile) {
    classifyFile(currentFile);
  }
});
topKSelect.addEventListener("change", () => {
  if (currentFile) {
    classifyFile(currentFile);
  }
});
speciesSearch.addEventListener("input", (event) => {
  renderSpeciesList(event.target.value);
});

loadInitialMetadata();
