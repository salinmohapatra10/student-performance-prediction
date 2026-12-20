const form = document.getElementById("prediction-form");
const button = document.getElementById("submit-btn");
const result = document.getElementById("result");
const errorBox = document.getElementById("error");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.classList.add("hidden");
  result.classList.add("hidden");
  button.disabled = true;
  button.textContent = "Generating prediction...";
  const values = Object.fromEntries(new FormData(form).entries());
  for (const key of ["study_hours", "attendance", "previous_score", "assignments_completed", "sleep_hours"]) {
    values[key] = Number(values[key]);
  }
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(values)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Prediction request failed.");
    document.getElementById("score").textContent = data.predicted_score.toFixed(1);
    document.getElementById("category").textContent = data.performance;
    document.getElementById("message").textContent = data.message;
    document.getElementById("bar").style.width = `${data.predicted_score}%`;
    result.classList.remove("hidden");
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.classList.remove("hidden");
  } finally {
    button.disabled = false;
    button.innerHTML = 'Predict student performance <span>→</span>';
  }
});
