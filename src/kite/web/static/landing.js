"use strict";

const copyButton = document.querySelector("#copy-command");
const installCommand = document.querySelector("#install-command");
const copyStatus = document.querySelector("#copy-status");

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(installCommand.textContent);
    copyButton.textContent = "Copied";
    copyStatus.textContent = "Install command copied.";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(installCommand);
    selection.removeAllRanges();
    selection.addRange(range);
    copyButton.textContent = "Selected";
    copyStatus.textContent = "Install command selected. Copy it with your keyboard.";
  }
});
