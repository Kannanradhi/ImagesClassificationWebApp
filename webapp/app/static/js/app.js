document.addEventListener("DOMContentLoaded", () => {
  const maxSizeMb = Number(document.body.dataset.maxSizeMb || "5");

  const state = {
    selectedFile: null,
    previewUrl: null,
    isPredicting: false,
    maxSizeMb,
  };

  const elements = {
    navToggle: document.getElementById("nav-toggle"),
    primaryNav: document.getElementById("primary-nav"),
    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("image-input"),
    uploadError: document.getElementById("upload-error"),
    uploadErrorText: document.getElementById("upload-error-text"),
    previewSection: document.getElementById("preview-section"),
    previewImage: document.getElementById("preview-image"),
    previewFilename: document.getElementById("preview-filename"),
    previewDimensions: document.getElementById("preview-dimensions"),
    previewFilesize: document.getElementById("preview-filesize"),
    previewStatusBadge: document.getElementById("preview-status-badge"),
    predictProgress: document.getElementById("predict-progress"),
    predictBtn: document.getElementById("predict-btn"),
    predictBtnLabel: document.querySelector("#predict-btn .btn-label"),
    clearBtn: document.getElementById("clear-btn"),
    resultClearBtn: document.getElementById("result-clear-btn"),
    resultSection: document.getElementById("prediction-result-section"),
    resultImage: document.getElementById("result-image"),
    resultImageCaption: document.getElementById("result-image-caption"),
    predictedClass: document.getElementById("predicted-class"),
    predictedConfidence: document.getElementById("predicted-confidence"),
    topPredictionsList: document.getElementById("top-predictions-list"),
    confidenceDisclaimer: document.getElementById("confidence-disclaimer"),
    toastContainer: document.getElementById("toast-container"),
  };

  function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    elements.toastContainer.appendChild(toast);

    window.setTimeout(() => {
      toast.remove();
    }, 3600);
  }

  function showError(message) {
    elements.uploadErrorText.textContent = message;
    elements.uploadError.classList.remove("hidden");
  }

  function clearError() {
    elements.uploadErrorText.textContent = "";
    elements.uploadError.classList.add("hidden");
  }

  function hideResult() {
    elements.resultSection.classList.add("hidden");
    elements.predictedClass.textContent = "—";
    elements.predictedConfidence.textContent = "0.00%";
    elements.topPredictionsList.innerHTML = "";
    elements.resultImage.removeAttribute("src");
    elements.resultImageCaption.textContent = "—";
  }

  async function resetAll() {
    if (state.isPredicting) return;

    state.selectedFile = null;
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }

    elements.fileInput.value = "";
    elements.previewImage.removeAttribute("src");
    elements.previewFilename.textContent = "—";
    elements.previewDimensions.textContent = "—";
    elements.previewFilesize.textContent = "—";
    elements.previewStatusBadge.textContent = "Ready to Predict";
    elements.previewStatusBadge.className = "chip chip-info";
    elements.previewSection.classList.add("hidden");
    elements.predictProgress.classList.add("hidden");

    hideResult();
    clearError();

    try {
      await fetch("/clear", { method: "POST" });
    } catch {
      // Client-side state is already reset even if background cleanup fails
    }

    showToast("Cleared previous image and prediction.", "info");
  }

  if (elements.navToggle && elements.primaryNav) {
    elements.navToggle.addEventListener("click", () => {
      const isOpen = elements.primaryNav.classList.toggle("is-open");
      elements.navToggle.setAttribute("aria-expanded", String(isOpen));
    });

    elements.primaryNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        elements.primaryNav.classList.remove("is-open");
        elements.navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  elements.clearBtn.addEventListener("click", resetAll);
  if (elements.resultClearBtn) {
    elements.resultClearBtn.addEventListener("click", resetAll);
  }

  const callbacks = { showError, clearError, hideResult, showToast };
  window.VisionAI.Upload.init(elements, state, callbacks);
  window.VisionAI.Prediction.init(elements, state, callbacks);
});
