window.VisionAI = window.VisionAI || {};

window.VisionAI.Upload = (() => {
  const ALLOWED_EXTENSIONS = new Set(["jpg", "jpeg", "png"]);
  const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/jpg", "image/png"]);

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function getExtension(filename) {
    const parts = filename.split(".");
    return parts.length > 1 ? parts.pop().trim().toLowerCase() : "";
  }

  function validateClientFile(file, maxSizeMb) {
    if (!file) {
      return "Please select an image file.";
    }
    const ext = getExtension(file.name);
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      return "Unsupported file format. Please select a JPG, JPEG, or PNG image.";
    }
    if (file.type && !ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) {
      return "Invalid image type. Only JPG, JPEG, and PNG images are supported.";
    }
    if (file.size === 0) {
      return "The selected file is empty. Please choose another image.";
    }
    const maxBytes = maxSizeMb * 1024 * 1024;
    if (file.size > maxBytes) {
      return `Image file is too large. Maximum allowed size is ${maxSizeMb} MB.`;
    }
    return null;
  }

  function loadPreviewDimensions(objectUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => reject(new Error("The selected file could not be decoded as a valid image."));
      img.src = objectUrl;
    });
  }

  function init(elements, state, callbacks) {
    const {
      dropZone,
      fileInput,
      previewSection,
      previewImage,
      previewFilename,
      previewDimensions,
      previewFilesize,
      previewStatusBadge,
    } = elements;

    async function handleFileSelection(file) {
      callbacks.clearError();
      const validationError = validateClientFile(file, state.maxSizeMb);
      if (validationError) {
        callbacks.showError(validationError);
        callbacks.showToast(validationError, "error");
        fileInput.value = "";
        return;
      }

      if (state.previewUrl) {
        URL.revokeObjectURL(state.previewUrl);
        state.previewUrl = null;
      }

      const objectUrl = URL.createObjectURL(file);
      try {
        const dims = await loadPreviewDimensions(objectUrl);
        state.selectedFile = file;
        state.previewUrl = objectUrl;

        previewImage.src = objectUrl;
        previewImage.alt = `Preview of ${file.name}`;
        previewFilename.textContent = file.name;
        previewDimensions.textContent = `${dims.width} × ${dims.height} px`;
        previewFilesize.textContent = formatBytes(file.size);
        previewStatusBadge.textContent = "Ready to Predict";
        previewStatusBadge.className = "chip chip-info";

        callbacks.hideResult();
        previewSection.classList.remove("hidden");
      } catch (err) {
        URL.revokeObjectURL(objectUrl);
        fileInput.value = "";
        callbacks.showError(err.message);
        callbacks.showToast(err.message, "error");
      }
    }

    dropZone.addEventListener("click", () => {
      if (!state.isPredicting) {
        fileInput.click();
      }
    });

    dropZone.addEventListener("keydown", (event) => {
      if ((event.key === "Enter" || event.key === " ") && !state.isPredicting) {
        event.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) {
        handleFileSelection(file);
      }
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (!state.isPredicting) {
          dropZone.classList.add("drag-active");
        }
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        dropZone.classList.remove("drag-active");
      });
    });

    dropZone.addEventListener("drop", (event) => {
      if (state.isPredicting) return;
      const files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length > 0) {
        handleFileSelection(files[0]);
      }
    });
  }

  return { init };
})();
