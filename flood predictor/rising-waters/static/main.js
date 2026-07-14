// Rising Waters — static/main.js
// Form validation + small interactive touches for the flood prediction UI.

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  if (form) {
    form.addEventListener("submit", (e) => {
      const inputs = form.querySelectorAll("input[type='number']");
      let valid = true;

      inputs.forEach((input) => {
        input.classList.remove("invalid");
        if (input.value.trim() === "" || isNaN(Number(input.value))) {
          valid = false;
          input.classList.add("invalid");
        }
      });

      if (!valid) {
        e.preventDefault();
        let banner = document.getElementById("client-error");
        if (!banner) {
          banner = document.createElement("div");
          banner.id = "client-error";
          banner.className = "error-banner";
          form.appendChild(banner);
        }
        banner.textContent = "Please enter a valid number for every field before submitting.";
      }
    });
  }

  // Animate the live gauge readout on the home page hero, purely cosmetic.
  const gaugeValue = document.getElementById("gauge-live-value");
  if (gaugeValue) {
    const base = 58;
    setInterval(() => {
      const jitter = (Math.random() * 6 - 3).toFixed(1);
      gaugeValue.textContent = (base + parseFloat(jitter)).toFixed(1) + "%";
    }, 2600);
  }
});
