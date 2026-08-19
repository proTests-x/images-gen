const form = document.querySelector("#generationForm");
const promptInput = document.querySelector("#prompt");
const characterCount = document.querySelector("#characterCount");
const generateButton = document.querySelector("#generateButton");
const processPanel = document.querySelector("#processPanel");
const processTitle = document.querySelector("#processTitle");
const processDetail = document.querySelector("#processDetail");
const timer = document.querySelector("#timer");
const progressBar = document.querySelector("#progressBar");
const results = document.querySelector("#results");
const imageGrid = document.querySelector("#imageGrid");
const translatedPrompt = document.querySelector("#translatedPrompt");
const learnButton = document.querySelector("#learnButton");
const selectionTitle = document.querySelector("#selectionTitle");
const selectionHelp = document.querySelector("#selectionHelp");
const choiceCount = document.querySelector("#choiceCount");
const toast = document.querySelector("#toast");
const gpuPill = document.querySelector("#gpuPill");
const gpuLabel = document.querySelector("#gpuLabel");
const previewDialog = document.querySelector("#previewDialog");
const dialogImage = document.querySelector("#dialogImage");
const dialogProfile = document.querySelector("#dialogProfile");
const dialogDownload = document.querySelector("#dialogDownload");

let currentGeneration = null;
let selectedImageId = null;
let timerInterval = null;
let progressInterval = null;

promptInput.addEventListener("input", () => {
  characterCount.textContent = `${promptInput.value.length} / 800`;
});

for (const control of ["steps", "guidance"]) {
  const input = document.querySelector(`#${control}`);
  const output = document.querySelector(`#${control}Value`);
  input.addEventListener("input", () => {
    output.value = input.value;
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = promptInput.value.trim();
  if (!prompt) {
    showToast("Escribe una idea antes de generar.");
    promptInput.focus();
    return;
  }

  const [width, height] = document
    .querySelector("#resolution")
    .value.split("x")
    .map(Number);
  const payload = {
    prompt,
    width,
    height,
    steps: Number(document.querySelector("#steps").value),
    guidance: Number(document.querySelector("#guidance").value),
  };

  beginGeneration();
  try {
    const response = await fetch("/api/generations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || "No fue posible completar la generacion.");
    }
    renderGeneration(data);
  } catch (error) {
    showToast(error.message);
  } finally {
    endGeneration();
  }
});

learnButton.addEventListener("click", async () => {
  if (!currentGeneration || !selectedImageId) return;
  learnButton.disabled = true;
  learnButton.textContent = "Aprendiendo...";

  try {
    const response = await fetch(
      `/api/generations/${currentGeneration.id}/selection`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: selectedImageId }),
      },
    );
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "No se pudo guardar la eleccion.");

    learnButton.textContent = data.learned ? "Eleccion aprendida ✓" : "Ya estaba aprendida ✓";
    selectionTitle.textContent = "Preferencia guardada en este equipo";
    selectionHelp.textContent = "El perfil elegido tendra mas influencia en la proxima serie.";
    choiceCount.textContent = data.stats.total_selections;
  } catch (error) {
    learnButton.disabled = false;
    learnButton.textContent = "Elegir y aprender";
    showToast(error.message);
  }
});

document.querySelector("#dialogClose").addEventListener("click", () => {
  previewDialog.close();
});

previewDialog.addEventListener("click", (event) => {
  if (event.target === previewDialog) previewDialog.close();
});

function beginGeneration() {
  generateButton.disabled = true;
  generateButton.querySelector(".button-label").textContent = "Creando la serie...";
  processPanel.classList.remove("hidden");
  results.classList.add("hidden");
  processTitle.textContent = "Traduciendo y afinando el prompt";
  processDetail.textContent = "Despues se generaran cuatro propuestas, una por una, en la GPU.";
  progressBar.style.width = "8%";

  const startedAt = Date.now();
  timerInterval = window.setInterval(() => {
    const elapsed = Math.floor((Date.now() - startedAt) / 1000);
    const minutes = String(Math.floor(elapsed / 60)).padStart(2, "0");
    const seconds = String(elapsed % 60).padStart(2, "0");
    timer.textContent = `${minutes}:${seconds}`;
    if (elapsed > 12) {
      processTitle.textContent = "Generando las cuatro propuestas";
      processDetail.textContent = "La generacion es secuencial para aprovechar los 6 GB de VRAM.";
    }
  }, 1000);

  let progress = 8;
  progressInterval = window.setInterval(() => {
    progress = Math.min(92, progress + Math.max(1, (92 - progress) * 0.06));
    progressBar.style.width = `${progress}%`;
  }, 1300);
}

function endGeneration() {
  window.clearInterval(timerInterval);
  window.clearInterval(progressInterval);
  progressBar.style.width = "100%";
  window.setTimeout(() => processPanel.classList.add("hidden"), 350);
  generateButton.disabled = false;
  generateButton.querySelector(".button-label").textContent = "Crear 4 imagenes";
}

function renderGeneration(generation) {
  currentGeneration = generation;
  selectedImageId = null;
  imageGrid.replaceChildren();
  translatedPrompt.textContent = `Prompt interpretado: “${generation.prompt_en}”`;
  learnButton.disabled = true;
  learnButton.textContent = "Elegir y aprender";
  selectionTitle.textContent = "Selecciona una propuesta";
  selectionHelp.textContent = "Tu eleccion mejora el perfil de las siguientes generaciones.";

  const ratio = `${generation.parameters.width} / ${generation.parameters.height}`;
  for (const image of generation.images) {
    const card = document.createElement("article");
    card.className = "image-card";
    card.dataset.imageId = image.id;
    card.style.setProperty("--image-ratio", ratio);
    card.tabIndex = 0;
    card.setAttribute("role", "radio");
    card.setAttribute("aria-checked", "false");
    card.setAttribute("aria-label", `Elegir propuesta ${image.profile_label}`);

    const picture = document.createElement("img");
    picture.src = image.url;
    picture.alt = `Propuesta ${image.index}: estilo ${image.profile_label}`;
    picture.loading = "eager";

    const footer = document.createElement("div");
    footer.className = "image-card-footer";

    const profileName = document.createElement("span");
    profileName.className = "profile-name";
    profileName.innerHTML = `<span class="choice-ring" aria-hidden="true"></span>${escapeHtml(image.profile_label)}`;

    const actions = document.createElement("div");
    actions.className = "image-actions";
    const preview = document.createElement("button");
    preview.className = "icon-button";
    preview.type = "button";
    preview.title = "Ampliar";
    preview.setAttribute("aria-label", "Ampliar imagen");
    preview.textContent = "⌕";
    preview.addEventListener("click", (event) => {
      event.stopPropagation();
      openPreview(image);
    });

    const download = document.createElement("a");
    download.className = "icon-button";
    download.href = image.url;
    download.download = `lumina-${image.profile}.png`;
    download.title = "Descargar";
    download.setAttribute("aria-label", "Descargar imagen PNG");
    download.textContent = "↓";
    download.addEventListener("click", (event) => event.stopPropagation());

    actions.append(preview, download);
    footer.append(profileName, actions);
    card.append(picture, footer);
    card.addEventListener("click", () => selectCard(card, image));
    card.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectCard(card, image);
      }
    });
    imageGrid.append(card);
  }

  results.classList.remove("hidden");
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function selectCard(card, image) {
  for (const candidate of imageGrid.querySelectorAll(".image-card")) {
    const selected = candidate === card;
    candidate.classList.toggle("selected", selected);
    candidate.setAttribute("aria-checked", String(selected));
  }
  selectedImageId = image.id;
  selectionTitle.textContent = `${image.profile_label} seleccionada`;
  selectionHelp.textContent = `Semilla ${image.seed} · lista para aprender tu preferencia.`;
  learnButton.disabled = false;
  learnButton.textContent = "Elegir y aprender";
}

function openPreview(image) {
  dialogImage.src = image.url;
  dialogProfile.textContent = `${image.profile_label} · semilla ${image.seed}`;
  dialogDownload.href = image.url;
  dialogDownload.download = `lumina-${image.profile}.png`;
  previewDialog.showModal();
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (!response.ok || !data.gpu?.available) throw new Error(data.gpu?.error);
    gpuPill.classList.add("ready");
    gpuLabel.textContent = `${data.gpu.name} · ${data.gpu.memory_gb} GB`;
  } catch (error) {
    gpuPill.classList.add("error");
    gpuLabel.textContent = "GPU no disponible";
  }
}

async function loadPreferences() {
  try {
    const response = await fetch("/api/preferences");
    if (!response.ok) return;
    const data = await response.json();
    choiceCount.textContent = data.total_selections || 0;
  } catch (_) {
    // El contador no debe impedir el uso del generador.
  }
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("visible");
  window.clearTimeout(showToast.timeout);
  showToast.timeout = window.setTimeout(() => toast.classList.remove("visible"), 6000);
}

function escapeHtml(value) {
  return value.replace(/[&<>'"]/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "'": "&#39;",
    '"': "&quot;",
  })[character]);
}

loadHealth();
loadPreferences();
