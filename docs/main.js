const FEATURE_NAMES = [
  "Temp",
  "Humidity",
  "Cloud_Cover",
  "Annual_Rainfall",
  "Jun_Sep_Rainfall",
];

const SCALER_MEAN = [28.077129824561407, 70.11193684210527, 53.47452631578947, 1124.7259578947367, 677.0504842105263];
const SCALER_SCALE = [3.8832289477107276, 14.74003689810221, 19.628315871045025, 549.5014524088, 286.8755508800776];
const MODEL_COEFS = [-0.02789718817273524, 0.6910347787027225, 0.5831003952696984, 1.0735859645305235, 0.966567618415909];
const MODEL_INTERCEPT = -0.18349217883917465;

function scaleFeatures(values) {
  return values.map((value, idx) => (value - SCALER_MEAN[idx]) / SCALER_SCALE[idx]);
}

function predictRisk(values) {
  const scaled = scaleFeatures(values);
  const logit = MODEL_INTERCEPT + scaled.reduce((sum, x, idx) => sum + x * MODEL_COEFS[idx], 0);
  const probability = 1 / (1 + Math.exp(-logit));
  return {
    probability,
    class: probability >= 0.5 ? 1 : 0,
  };
}

function formatReadout(values) {
  return FEATURE_NAMES.map((name, idx) => {
    const labelMap = {
      Temp: "Temperature",
      Humidity: "Humidity",
      Cloud_Cover: "Cloud cover",
      Annual_Rainfall: "Annual rainfall",
      Jun_Sep_Rainfall: "Jun–Sep rainfall",
    };
    return `<div><span>${labelMap[name] || name}</span><b>${values[idx]}${name === "Temp" ? " °C" : name === "Humidity" || name === "Cloud_Cover" ? " %" : " mm"}</b></div>`;
  }).join("");
}

function showResult(result, values) {
  const shell = document.getElementById("result-shell");
  const title = document.getElementById("result-title");
  const copy = document.getElementById("result-copy");
  const badge = document.getElementById("result-badge");
  const readout = document.getElementById("result-readout");

  if (result.class === 1) {
    shell.classList.remove("safe");
    shell.classList.add("danger");
    badge.textContent = "⚠";
    title.textContent = "High flood risk predicted";
    copy.textContent = "The model indicates a flood risk in these current conditions. Prepare to issue advisories and monitor river gauges closely.";
  } else {
    shell.classList.remove("danger");
    shell.classList.add("safe");
    badge.textContent = "✓";
    title.textContent = "No significant flood risk";
    copy.textContent = "These readings do not match the flood pattern. Continue routine monitoring and update values as conditions change.";
  }

  readout.innerHTML = formatReadout(values);
  shell.classList.remove("hidden");
  shell.scrollIntoView({ behavior: "smooth" });
}

function validateValues(values) {
  return values.every((value) => typeof value === "number" && !Number.isNaN(value));
}

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const errorBanner = document.getElementById("form-error");
  const resultShell = document.getElementById("result-shell");
  const resetButton = document.getElementById("reset-button");

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const values = FEATURE_NAMES.map((name) => {
      const input = document.getElementById(name);
      return parseFloat(input.value.trim());
    });

    if (!validateValues(values)) {
      errorBanner.textContent = "Please enter a valid number for every field before submitting.";
      errorBanner.classList.remove("hidden");
      return;
    }

    errorBanner.classList.add("hidden");
    const prediction = predictRisk(values);
    showResult(prediction, values);
  });

  resetButton.addEventListener("click", () => {
    resultShell.classList.add("hidden");
    document.getElementById("predict-form").reset();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  const gaugeValue = document.getElementById("gauge-live-value");
  if (gaugeValue) {
    setInterval(() => {
      const jitter = (Math.random() * 6 - 3).toFixed(1);
      gaugeValue.textContent = `${(58 + parseFloat(jitter)).toFixed(1)}%`;
    }, 2600);
  }
});
