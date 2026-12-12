window.VisionAI = window.VisionAI || {};

window.VisionAI.Prediction = (() => {
  function setLoadingState(elements, state, isLoading) {
    state.isPredicting = isLoading;
    elements.predictBtn.disabled = isLoading;
    elements.clearBtn.disabled = isLoading;
    elements.predictBtnLabel.textContent = isLoading ? "Predicting..." : "Predict Image";
    elements.predictProgress.classList.toggle("hidden", !isLoading);

    if (isLoading) {
      elements.previewStatusBadge.textContent = "Processing...";
      elements.previewStatusBadge.className = "chip chip-info";
    }
  }

  function renderPredictionResult(elements, state, data) {
    elements.resultImage.src = state.previewUrl || "";
    elements.resultImage.alt = `Classified image: ${data.predicted_class}`;
    elements.resultImageCaption.textContent =
      (data.image_info && data.image_info.filename) ||
      (state.selectedFile ? state.selectedFile.name : "");

    elements.predictedClass.textContent = data.predicted_class;
    elements.predictedConfidence.textContent = `${Number(data.confidence).toFixed(2)}%`;

    elements.topPredictionsList.innerHTML = "";
    (data.top_predictions || []).forEach((item, index) => {
      const pct = Math.max(0, Math.min(100, Number(item.confidence) || 0));
      const li = document.createElement("li");
      li.className = `prediction-bar-item${index === 0 ? " is-top" : ""}`;

      const header = document.createElement("div");
      header.className = "prediction-bar-header";

      const labelSpan = document.createElement("span");
      const rankSpan = document.createElement("span");
      rankSpan.className = "prediction-bar-rank";
      rankSpan.textContent = `#${index + 1}`;

      const nameText = document.createTextNode(item.class_name);
      labelSpan.appendChild(rankSpan);
      labelSpan.appendChild(nameText);

      const scoreSpan = document.createElement("span");
      scoreSpan.className = "prediction-bar-score";
      scoreSpan.textContent = `${pct.toFixed(2)}%`;

      header.appendChild(labelSpan);
      header.appendChild(scoreSpan);

      const track = document.createElement("div");
      track.className = "prediction-bar-track";
      const fill = document.createElement("div");
      fill.className = "prediction-bar-fill";
      fill.style.width = `${pct}%`;
      track.appendChild(fill);

      li.appendChild(header);
      li.appendChild(track);
      elements.topPredictionsList.appendChild(li);
    });

    if (data.confidence_note) {
      elements.confidenceDisclaimer.textContent = data.confidence_note;
    }

    elements.previewStatusBadge.textContent = "Classified";
    elements.previewStatusBadge.className = "chip chip-success";
    elements.resultSection.classList.remove("hidden");
    elements.resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function submitPrediction(elements, state, callbacks) {
    if (state.isPredicting) return;

    if (!state.selectedFile) {
      const msg = "Please select an image before clicking Predict Image.";
      callbacks.showError(msg);
      callbacks.showToast(msg, "error");
      return;
    }

    callbacks.clearError();
    setLoadingState(elements, state, true);

    try {
      const formData = new FormData();
      formData.append("image", state.selectedFile);

      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      let payload;
      try {
        payload = await response.json();
      } catch {
        throw new Error("Server returned an unexpected response.");
      }

      if (!response.ok || !payload.success) {
        const message = payload.error || "Failed to classify the uploaded image.";
        callbacks.showError(message);
        callbacks.showToast(message, "error");
        elements.previewStatusBadge.textContent = "Prediction Failed";
        elements.previewStatusBadge.className = "chip";
        return;
      }

      renderPredictionResult(elements, state, payload);
      callbacks.showToast(
        `Predicted: ${payload.predicted_class} (${Number(payload.confidence).toFixed(2)}%)`,
        "success"
      );
    } catch (err) {
      const message = err.message || "Network error while sending image for prediction.";
      callbacks.showError(message);
      callbacks.showToast(message, "error");
      elements.previewStatusBadge.textContent = "Error";
      elements.previewStatusBadge.className = "chip";
    } finally {
      setLoadingState(elements, state, false);
    }
  }

  function init(elements, state, callbacks) {
    elements.predictBtn.addEventListener("click", () => {
      submitPrediction(elements, state, callbacks);
    });
  }

  return { init };
})();
