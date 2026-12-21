const menuButton = document.querySelector('.menu-toggle');
const siteNav = document.querySelector('#site-nav');

menuButton?.addEventListener('click', () => {
  const isOpen = siteNav.classList.toggle('open');
  menuButton.setAttribute('aria-expanded', String(isOpen));
  menuButton.textContent = isOpen ? 'Close' : 'Menu';
});

siteNav?.querySelectorAll('a').forEach((link) => {
  link.addEventListener('click', () => {
    siteNav.classList.remove('open');
    menuButton?.setAttribute('aria-expanded', 'false');
    if (menuButton) menuButton.textContent = 'Menu';
  });
});

const form = document.querySelector('#question-form');
const answerCard = document.querySelector('#answer-card');
const answerLabel = document.querySelector('#answer-label');
const answerConfidence = document.querySelector('#answer-confidence');
const confidenceFill = document.querySelector('#confidence-fill');

function previewPrediction(question) {
  const lowerQuestion = question.toLowerCase();
  if (/(unclear|uncertain|limited|insufficient|maybe)/.test(lowerQuestion)) {
    return { decision: 'maybe', confidence: 0.62 };
  }
  if (/(not|no effect|ineffective|harm|risk)/.test(lowerQuestion)) {
    return { decision: 'no', confidence: 0.74 };
  }
  return { decision: 'yes', confidence: 0.87 };
}

form?.addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = new FormData(form).get('question')?.toString().trim() ?? '';
  if (!question) return;

  const submitButton = form.querySelector('button[type="submit"]');
  const originalLabel = submitButton.innerHTML;
  submitButton.disabled = true;
  submitButton.textContent = 'Classifying…';
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Prediction failed');
    answerLabel.textContent = result.decision;
    answerConfidence.textContent = `${Math.round(result.confidence * 100)}% confidence`;
    confidenceFill.style.width = `${result.confidence * 100}%`;
    document.querySelector('#answer-note').textContent = 'Model-backed result. Educational prototype only—not medical advice.';
    answerCard.hidden = false;
    answerCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (error) {
    const preview = previewPrediction(question);
    answerCard.hidden = false;
    answerLabel.textContent = preview.decision;
    answerConfidence.textContent = `${Math.round(preview.confidence * 100)}% preview confidence`;
    confidenceFill.style.width = `${preview.confidence * 100}%`;
    document.querySelector('#answer-note').textContent = 'Static preview mode. For the saved Python model, run: python web/server.py';
    answerCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } finally {
    submitButton.disabled = false;
    submitButton.innerHTML = originalLabel;
  }
});
