"""EchoLens landing page components."""
import gradio as gr

PROJECT_NAME = "EchoLens"
TAGLINE_TOP = "See the world."
TAGLINE_ACCENT = "Hear it back."
DESCRIPTION = (
    "EchoLens captures live video from your camera, runs a vision-language model "
    "to describe each scene as it unfolds, and speaks every update aloud with "
    "smart frame gating and cooldown control."
)

HOW_IT_WORKS_STEPS = [
    (
        "01",
        "Smart Frame Gating",
        "Monitors live webcam frames and triggers inference only when the scene changes or the capture interval elapses.",
    ),
    (
        "02",
        "Vision-Language Captioning",
        "Describes the active frame using Hugging Face BLIP (or a custom CNN–LSTM / Attention checkpoint).",
    ),
    (
        "03",
        "Spoken Narration",
        "Synthesizes natural speech via edge-tts with automatic offline pyttsx3 fallback and repeat suppression.",
    ),
]

CAPABILITIES = [
    ("Frame-Diff Trigger", "Skips static frames to keep CPU/GPU usage responsive"),
    ("Autoplay-Ready Audio", "One-click unlock ensures spoken captions play smoothly"),
    ("Live Pipeline Controls", "Tune diff threshold, interval, and cooldown on the fly"),
    ("Resilient TTS Fallback", "Seamless switch to pyttsx3 when cloud TTS is unavailable"),
]

TECH_STACK = [
    "Python 3.11+",
    "PyTorch",
    "Transformers (BLIP)",
    "OpenCV",
    "edge-tts & pyttsx3",
    "Gradio 6",
]

CTA_TEXT = "Launch Live Studio →"


def _hero_html() -> str:
    return f"""
    <section class="el-hero-grid">
      <div class="el-hero-copy">
        <div class="el-eyebrow">
          <span class="el-eyebrow-dot"></span>
          Real-Time Multimodal Scene Narration
        </div>
        <h1 class="el-hero-title">
          {TAGLINE_TOP}<br>
          <span class="el-hero-accent">{TAGLINE_ACCENT}</span>
        </h1>
        <p class="el-hero-lead">{DESCRIPTION}</p>
        <div class="el-metrics-row">
          <div class="el-metric">
            <span class="el-metric-val">BLIP</span>
            <span class="el-metric-lbl">Vision-Language</span>
          </div>
          <div class="el-metric-sep"></div>
          <div class="el-metric">
            <span class="el-metric-val">1.0s</span>
            <span class="el-metric-lbl">Max Frame Cadence</span>
          </div>
          <div class="el-metric-sep"></div>
          <div class="el-metric">
            <span class="el-metric-val">Dual TTS</span>
            <span class="el-metric-lbl">Neural + Offline</span>
          </div>
        </div>
      </div>

      <div class="el-preview-card" aria-hidden="true">
        <div class="el-preview-topbar">
          <span class="el-live-pill">
            <span class="el-live-dot"></span>
            LIVE STUDIO PREVIEW
          </span>
          <span class="el-preview-meta">640×480 • RGB</span>
        </div>

        <div class="el-viewfinder">
          <span class="el-corner el-tl"></span>
          <span class="el-corner el-tr"></span>
          <span class="el-corner el-bl"></span>
          <span class="el-corner el-br"></span>

          <div class="el-reticle">
            <svg width="56" height="56" viewBox="0 0 56 56" fill="none">
              <circle cx="28" cy="28" r="18" stroke="rgba(253,164,175,0.78)" stroke-width="1.5" stroke-dasharray="4 4"/>
              <circle cx="28" cy="28" r="7" stroke="#F8FAFC" stroke-width="1.5"/>
              <circle cx="28" cy="28" r="2.5" fill="#FDA4AF"/>
            </svg>
            <span class="el-reticle-label">Scene Locked • Diff 34.2</span>
          </div>

          <div class="el-preview-caption">
            <span class="el-caption-tag">CAPTION</span>
            <span class="el-caption-sample">"a person holding a ceramic mug at a wooden desk"</span>
          </div>
        </div>

        <div class="el-preview-audio">
          <div class="el-eq-bars">
            <span></span><span></span><span></span><span></span><span></span><span></span><span></span>
          </div>
          <span class="el-audio-label">Speaking via AriaNeural • Cooldown 5.0s</span>
        </div>
      </div>
    </section>
    """


def _how_it_works_html() -> str:
    cards = "".join(
        f"""
        <div class="el-step-card">
          <div class="el-step-num">{num}</div>
          <h3 class="el-step-title">{title}</h3>
          <p class="el-step-desc">{desc}</p>
        </div>
        """
        for num, title, desc in HOW_IT_WORKS_STEPS
    )
    return f"""
    <section class="el-section">
      <div class="el-section-head">
        <span class="el-section-kicker">Workflow</span>
        <h2 class="el-section-title">How EchoLens works</h2>
      </div>
      <div class="el-bento-3">{cards}</div>
    </section>
    """


def _capabilities_and_stack_html() -> str:
    caps_html = "".join(
        f"""
        <li class="el-cap-item">
          <span class="el-cap-check">✓</span>
          <div>
            <strong>{title}</strong>
            <span>{desc}</span>
          </div>
        </li>
        """
        for title, desc in CAPABILITIES
    )
    chips_html = "".join(f"<span class='el-tech-chip'>{tech}</span>" for tech in TECH_STACK)
    return f"""
    <section class="el-bento-2">
      <div class="el-info-card">
        <span class="el-section-kicker">Design</span>
        <h3 class="el-card-title">Built for live reliability</h3>
        <ul class="el-cap-list">{caps_html}</ul>
      </div>
      <div class="el-info-card">
        <span class="el-section-kicker">Architecture</span>
        <h3 class="el-card-title">Powered by open tools</h3>
        <p class="el-card-sub">
          Zero training required out of the box — runs locally on CPU/GPU or deploys cleanly to Hugging Face Spaces.
        </p>
        <div class="el-tech-chips">{chips_html}</div>
      </div>
    </section>
    """


def build_landing_page():
    """Return a Gradio Blocks-compatible layout for the landing page."""
    with gr.Group(elem_id="landing-page", elem_classes=["el-page-wrapper"]) as landing:
        gr.HTML(_hero_html(), container=False, padding=False, apply_default_css=False)

        with gr.Row(elem_classes=["el-cta-row"]):
            cta_btn = gr.Button(
                CTA_TEXT,
                variant="primary",
                size="lg",
                elem_id="launch-studio-btn",
                elem_classes=["el-cta-button"],
                scale=0,
            )
            gr.HTML(
                "<span class='el-cta-hint'>Requires browser camera permission on <code>localhost</code> or <code>HTTPS</code></span>",
                container=False,
                padding=False,
                apply_default_css=False,
            )

        gr.HTML(_how_it_works_html(), container=False, padding=False, apply_default_css=False)
        gr.HTML(_capabilities_and_stack_html(), container=False, padding=False, apply_default_css=False)

    return landing, cta_btn
