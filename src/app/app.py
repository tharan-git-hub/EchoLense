"""EchoLens Gradio web app entry point."""
import os
import gradio as gr
from src.app.theme import echolens_theme
from src.app.landing import build_landing_page
from src.app.transcriber import build_transcriber_page

# ----------------------------------------------------------------------
# Custom CSS – details the theme tokens can't express
# ----------------------------------------------------------------------
GLOBAL_CSS = """
/* --------------------------------------------------------------
   Google Fonts are loaded by the theme (Inter, Playfair Display)
   -------------------------------------------------------------- */

/* ---------- Page transition (fade‑slide) ---------- */
.page-wrapper {
    position: relative;
}
.page-enter, .page-leave {
    transition: opacity 300ms ease, transform 300ms ease;
}
.page-enter {
    opacity: 0;
    transform: translateY(12px);
}
.page-enter-active {
    opacity: 1;
    transform: translateY(0);
}
.page-leave {
    opacity: 1;
    transform: translateY(0);
}
.page-leave-active {
    opacity: 0;
    transform: translateY(-12px);
}

/* ---------- Hero ---------- */
.hero-section {
    text-align: center;
    padding: 4rem 2rem;
}
.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 3.5rem;
    font-weight: 700;
    color: #5B1A2E;
    letter-spacing: 0.04em;
    margin-bottom: 0.5rem;
}
.hero-tagline {
    font-family: 'Inter', sans-serif;
    font-size: 1.25rem;
    color: #2A2420;
    line-height: 1.6;
    margin-bottom: 2rem;
}

/* ---------- Section cards ---------- */
.section-card {
    background: #FDFBFB;
    border-radius: 12px;
    box-shadow: 0 4px 24px rgba(91,26,46,0.08);
    padding: 2.5rem 2rem;
    border-top: 2px solid #C9A96A;   /* champagne accent */
    margin-bottom: 2rem;
}
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 600;
    color: #5B1A2E;
    margin-bottom: 1rem;
}
.step-list { list-style: none; padding: 0; margin: 0; }
.step-item {
    font-family: 'Inter', sans-serif;
    font-size: 1rem;
    color: #2A2420;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.step-number {
    background: #C9A96A;
    color: #5B1A2E;
    font-weight: 600;
    width: 2rem; height: 2rem;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
}

/* ---------- Tech chips ---------- */
.tech-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.tech-chip {
    background: #FFF8E8;
    color: #5B1A2E;
    font-family: 'Inter', sans-serif;
    font-size: 0.875rem;
    font-weight: 500;
    padding: 0.35rem 0.75rem;
    border-radius: 6px;
}

/* ---------- Primary CTA button ---------- */
.cta-button {
    /* Gradio primary button already styled by theme;
       we only add the subtle lift */
}
.cta-button:hover,
.cta-button:focus {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(91,26,46,0.25);
    transition: transform 150ms ease, box-shadow 150ms ease;
}

/* ---------- Transcriber card ---------- */
.transcriber-card {
    background: #FDFBFB;
    border-radius: 12px;
    box-shadow: 0 4px 24px rgba(91,26,46,0.08);
    padding: 2rem;
    max-width: 720px;
    margin: 0 auto;
}
.camera-frame {
    aspect-ratio: 4 / 3;
    border-radius: 8px;
    overflow: hidden;
    background: #EDE8E5;
}
.caption-box {
    font-family: 'Inter', sans-serif;
    font-size: 1rem;
    color: #2A2420;
    background: #FFFFFF;
    border: 1px solid rgba(91,26,46,0.12);
    border-radius: 8px;
    padding: 1rem;
    margin-top: 1rem;
    line-height: 1.5;
}
.caption-box.caption-new {
    border-bottom: 2px solid #C9A96A;
    transition: border-color 300ms ease;
}

/* ---------- Buttons hover lift (global) ---------- */
.gr-button-primary:hover,
.gr-button-primary:focus {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(91,26,46,0.25);
    transition: transform 150ms ease, box-shadow 150ms ease;
}

/* ---------- Debug log ---------- */
.debug-log {
    font-family: 'Inter', monospace;
    font-size: 0.75rem;
    color: #7A7068;
    background: #F5F3F2;
    border-radius: 8px;
    padding: 1rem;
    margin-top: 1rem;
    white-space: pre-wrap;
}

/* ---------- Enable Audio button ---------- */
.enable-audio-btn {
    /* uses primary button styling */
}
"""

LAUNCH_KWARGS = {
    "theme": echolens_theme,
    "css": GLOBAL_CSS,
}


# ----------------------------------------------------------------------
def create_app():
    with gr.Blocks(title="EchoLens") as demo:
        # State to track active page
        page_state = gr.State(value="landing")

        # ----- Landing page -----
        landing_group, cta_btn = build_landing_page()

        # ----- Transcriber page (real) -----
        transcriber_group, back_btn = build_transcriber_page()
        transcriber_group.visible = False  # start hidden

        # ----- Navigation logic -----
        def go_to_transcriber():
            return (
                gr.update(visible=False),  # hide landing
                gr.update(visible=True),   # show transcriber
                "transcriber",
            )

        def go_to_landing():
            return (
                gr.update(visible=True),   # show landing
                gr.update(visible=False),  # hide transcriber
                "landing",
            )

        cta_btn.click(
            go_to_transcriber,
            inputs=None,
            outputs=[landing_group, transcriber_group, page_state],
        )
        back_btn.click(
            go_to_landing,
            inputs=None,
            outputs=[landing_group, transcriber_group, page_state],
        )

    return demo


if __name__ == "__main__":
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    share = os.getenv("GRADIO_SHARE", "false").lower() == "true"

    app = create_app()
    print(f"\n=== EchoLens is starting ===")
    print(f"Open the app in a browser at: http://localhost:{server_port}")
    if share:
        print("A temporary public link will also be created (share=True).")
    print("===============================\n")

    app.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        **LAUNCH_KWARGS,
    )