"""EchoLens landing page components."""
import gradio as gr

# ----- Editable copy -------------------------------------------------
PROJECT_NAME = "EchoLens"
TAGLINE = "See the world. Hear it back."
DESCRIPTION = (
    "EchoLens captures live video from your camera, runs a state‑of‑the‑art "
    "vision‑language model to describe each scene, and speaks the description "
    "aloud in real time — giving you an instant audio feed of what's in view."
)

HOW_IT_WORKS_STEPS = [
    "📷 Camera captures a frame",
    "🤖 AI model (BLIP) generates a caption",
    "🔊 Text is spoken aloud via edge‑tts",
    "🔁 Repeats continuously for live narration",
]

TECH_STACK = [
    "Python",
    "PyTorch",
    "HuggingFace Transformers (BLIP)",
    "OpenCV",
    "edge‑tts",
    "Gradio",
]

CTA_TEXT = "Try It Out"
# --------------------------------------------------------------------


def build_landing_page():
    """Return a Gradio Blocks‑compatible layout for the landing page."""
    with gr.Group(elem_id="landing-page", elem_classes=["page-wrapper"]) as landing:
        # ---- Hero ----
        with gr.Column(elem_classes=["hero-section"]):
            gr.Markdown(f"<h1 class='hero-title'>{PROJECT_NAME}</h1>")
            gr.Markdown(f"<p class='hero-tagline'>{TAGLINE}</p>")
            gr.Markdown(f"<p style='max-width: 720px; margin: 0 auto 2rem;'>{DESCRIPTION}</p>")

        # ---- How it works ----
        with gr.Column(elem_classes=["section-card"]):
            gr.Markdown("<h2 class='section-title'>How it works</h2>")
            steps_html = "".join(
                f"<li class='step-item'><span class='step-number'>{i+1}</span>{step}</li>"
                for i, step in enumerate(HOW_IT_WORKS_STEPS)
            )
            gr.HTML(f"<ul class='step-list'>{steps_html}</ul>")

        # ---- Tech stack ----
        with gr.Column(elem_classes=["section-card"]):
            gr.Markdown("<h2 class='section-title'>Tech stack</h2>")
            chips_html = "".join(
                f"<span class='tech-chip'>{tech}</span>" for tech in TECH_STACK
            )
            gr.HTML(f"<div class='tech-chips'>{chips_html}</div>")

        # ---- CTA ----
        cta_btn = gr.Button(CTA_TEXT, variant="primary", size="lg", elem_classes=["cta-button"])

    return landing, cta_btn