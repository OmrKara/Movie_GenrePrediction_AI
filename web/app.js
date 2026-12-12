const $ = (id) => document.getElementById(id);
const modelSelect = $("model-select");
const textarea = $("description");
const messages = $("messages");
const form = $("composer-form");
const study = $("study");
const catalog = new Map();
const names = {
  Action: "Aksiyon",
  Comedy: "Komedi",
  Drama: "Dram",
  Horror: "Korku",
  Romance: "Romantik",
};
const examples = {
  1146220: {
    label: "Romantik",
    text: "In a once thriving Arizona mining town, a woman starts renovating an abandoned brothel and meets the ghosts who still haunt it.",
  },
  1465987: {
    label: "Dram",
    text: "Tender exploration of a disconnected relationship between a beautiful stage performer from China, who is trying to preserve her dignity, and a Malay motorcycle gangster, who clings on to their love hopelessly.",
  },
};
const score = (value) =>
  value.toLocaleString("tr-TR", {
    minimumFractionDigits: 4,
    maximumFractionDigits: 4,
  });
const pct = (value) =>
  "%" + (100 * value).toLocaleString("tr-TR", { maximumFractionDigits: 1 });
let busy = false;

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
function compose() {
  textarea.style.height = "auto";
  textarea.style.height = Math.min(textarea.scrollHeight, 180) + "px";
  $("character-count").textContent = textarea.value.length + " / 5000";
  $("send-button").disabled = busy || !catalog.size || !textarea.value.trim();
}
function fillInput(text) {
  textarea.value = text;
  compose();
  textarea.focus();
}
async function loadModels() {
  const response = await fetch("/api/models");
  if (!response.ok) throw Error("Model listesi yüklenemedi.");
  const { models } = await response.json();
  const visible = models
    .filter((m) => m.id !== "u8_selected_mlp")
    .sort((a, b) => b.macro_f1 - a.macro_f1);
  modelSelect.replaceChildren();
  for (const model of visible) {
    catalog.set(model.id, model);
    const option = el(
      "option",
      "",
      model.title + " · F1 " + score(model.macro_f1),
    );
    option.value = model.id;
    modelSelect.append(option);
  }
  modelSelect.disabled = false;
  for (const m of visible
    .filter((x) => Number.isFinite(x.test_macro_f1))
    .sort((a, b) => b.test_macro_f1 - a.test_macro_f1)) {
    const row = el("tr");
    row.append(
      el("th", "", m.title),
      el("td", "", score(m.macro_f1)),
      el("td", "", score(m.test_macro_f1)),
    );
    $("score-table").append(row);
  }
  compose();
}
function renderResult(body, result, text, model) {
  const card = el("section", "result-card");
  const heading = el("div", "result-top");
  heading.append(
    el("h2", "", "Tahmin edilen türler"),
    el("span", "threshold", "Karar eşiği " + pct(result.threshold)),
  );
  const chips = el("div", "prediction-chips");
  for (const label of result.predicted_labels)
    chips.append(el("span", "chip", names[label]));
  if (!chips.childElementCount)
    chips.append(el("span", "chip empty", "Eşiği geçen tür yok"));
  const list = el("div", "probability-list");
  for (const [label, value] of Object.entries(result.probabilities).sort(
    (a, b) => b[1] - a[1],
  )) {
    const row = el("div", "probability-row");
    const track = el("div", "probability-track");
    const fill = el(
      "div",
      result.predicted_labels.includes(label)
        ? "probability-fill"
        : "probability-fill below",
    );
    fill.style.width = value * 100 + "%";
    track.append(fill);
    row.append(
      el("span", "", names[label]),
      track,
      el("span", "probability-value", pct(value)),
    );
    list.append(row);
  }
  card.append(heading, chips, list);
  const example = Object.values(examples).find((e) => e.text === text);
  if (example)
    card.append(
      el("p", "example-label", "Bu filmin katalog etiketi: " + example.label),
    );
  if (result.u10_cluster)
    card.append(
      el(
        "p",
        "model-footnote",
        "U10 · Benzer açıklamaların kümesi: " +
          result.u10_cluster +
          " / 5. Küme numarası bir tür etiketi taşımaz.",
      ),
    );
  const metrics =
    "Doğrulama F1 " +
    score(model.macro_f1) +
    (Number.isFinite(model.test_macro_f1)
      ? " · Test F1 " + score(model.test_macro_f1)
      : "");
  card.append(el("p", "model-footnote", metrics));
  if (model.id === "u6_linear_svm")
    card.append(
      el(
        "p",
        "model-footnote",
        "SVM yüzdeleri kalibre edilmemiş karar skorlarıdır.",
      ),
    );
  const again = el("button", "link-button", "Aynı metni başka modelle dene");
  again.type = "button";
  again.onclick = () => {
    if (!busy) {
      fillInput(text);
      modelSelect.focus();
    }
  };
  card.append(again);
  body.replaceChildren(card);
}
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = textarea.value.trim();
  const model = catalog.get(modelSelect.value);
  if (!text || busy || !model) return;
  busy = true;
  compose();
  modelSelect.disabled = textarea.disabled = $("new-chat").disabled = true;
  $("welcome").hidden = true;
  const user = el("article", "message user");
  user.append(el("div", "user-bubble", text));
  const reply = el("article", "message assistant-message");
  const title = el("div", "assistant-heading", model.title);
  const body = el("div", "assistant-body");
  body.append(el("div", "loading", "Tür skorları hesaplanıyor…"));
  reply.append(title, body);
  messages.append(user, reply);
  reply.scrollIntoView({ block: "nearest" });
  const loadHint = setTimeout(() => {
    if (model.id === "u9_minilm_lr" && !Object.values(examples).some(e => e.text === text)) {
      body.textContent = "MiniLM hazırlanıyor. İlk özel açıklamada model dosyalarının yüklenmesi biraz sürebilir.";
    }
  }, 5000);
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description: text, model: model.id }),
    });
    if (!response.ok)
      throw Error(
        "Tahmin tamamlanamadı. Metni koruduk, tekrar deneyebilirsin.",
      );
    renderResult(body, await response.json(), text, model);
    textarea.value = "";
  } catch (err) {
    body.replaceChildren(el("p", "error-text", err.message));
  } finally {
    clearTimeout(loadHint);
    busy = false;
    modelSelect.disabled = textarea.disabled = $("new-chat").disabled = false;
    compose();
    reply.scrollIntoView({ block: "nearest" });
  }
});
textarea.addEventListener("input", compose);
textarea.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document
  .querySelectorAll("[data-film]")
  .forEach((b) => (b.onclick = () => fillInput(examples[b.dataset.film].text)));
$("new-chat").onclick = () => {
  messages.replaceChildren();
  $("welcome").hidden = false;
  fillInput("");
};
$("show-results").onclick = () => study.showModal();
$("close-study").onclick = () => study.close();
loadModels().catch(() =>
  messages.append(
    el(
      "p",
      "error-text",
      "Model listesi yüklenemedi. Sayfayı yenileyerek tekrar dene.",
    ),
  ),
);
