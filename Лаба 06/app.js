"use strict";

const fileInput = document.querySelector("#file");
const preview = document.querySelector("#preview");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
let model;

fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (!file) return;
  preview.hidden = true;
  results.replaceChildren();
  if (!file.type.startsWith("image/")) {
    status.textContent = "Выберите файл изображения.";
    return;
  }
  fileInput.disabled = true;
  const url = URL.createObjectURL(file);
  try {
    preview.src = url;
    await preview.decode();
    preview.hidden = false;
    status.textContent = model ? "Распознавание…" : "Загрузка модели…";
    model ??= await mobilenet.load({ version: 2, alpha: 1 });
    const predictions = await model.classify(preview, 5);
    for (const { className, probability } of predictions) {
      const item = document.createElement("li");
      item.textContent = `${className} — ${(100 * probability).toFixed(1)} %`;
      results.append(item);
    }
    status.textContent = "Распознавание завершено.";
  } catch (error) {
    status.textContent = `Не удалось обработать изображение: ${error.message}`;
  } finally {
    URL.revokeObjectURL(url);
    fileInput.disabled = false;
  }
});
