"""EchoLens Gradio web app entry point."""
import os

import gradio as gr

from src.app.landing import build_landing_page
from src.app.theme import echolens_theme
from src.app.transcriber import build_transcriber_page

# ----------------------------------------------------------------------
# Google Fonts injected into <head>
# ----------------------------------------------------------------------
HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap" rel="stylesheet">
"""

# ----------------------------------------------------------------------
# Global High-Contrast Full-Width Website CSS (Slate + Rich Burgundy)
# ----------------------------------------------------------------------
GLOBAL_CSS = """
:root,
.gradio-container {
    color-scheme: light !important;
    --el-bg: #F8FAFC;
    --el-surface: #FFFFFF;
    --el-surface-subtle: #F1F5F9;
    --el-ink: #0F172A;
    --el-ink-secondary: #334155;
    --el-ink-muted: #475569;
    --el-brand: #7C1D35;
    --el-brand-hover: #641428;
    --el-brand-dark: #521021;
    --el-brand-soft: #FDF2F4;
    --el-brand-border: #F5CFD7;
    --el-border: #E2E8F0;
    --el-border-strong: #CBD5E1;
    --el-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
    --el-shadow-lg: 0 16px 40px rgba(15, 23, 42, 0.09);
}

html, body, .gradio-container {
    background:
        radial-gradient(1100px 460px at 6% -6%, rgba(124, 29, 53, 0.08), transparent 60%),
        radial-gradient(900px 420px at 94% 0%, rgba(159, 18, 57, 0.05), transparent 55%),
        var(--el-bg) !important;
    color: var(--el-ink) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    margin: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
}

/* Override Gradio's narrow centered form wrappers so UI fills the full screen */
.gradio-container > .main,
.gradio-container .main > .wrap,
.gradio-container .contain,
.gradio-container .app {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
}

.gradio-container > .main,
.gradio-container .contain {
    padding: 1.25rem clamp(1.25rem, 3.5vw, 3.5rem) 3rem !important;
    box-sizing: border-box !important;
}

/* Strip boxy default Gradio group borders around custom pages */
.el-page-wrapper {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    width: 100% !important;
}

/* ---------- Shared Brand Topbar ---------- */
.el-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    width: 100%;
    padding: 0.9rem 1.5rem;
    margin-bottom: 2rem;
    background: var(--el-surface);
    border: 1px solid var(--el-border);
    border-radius: 16px;
    box-shadow: var(--el-shadow);
    box-sizing: border-box;
}

.el-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}

.el-brand-mark {
    width: 42px;
    height: 42px;
    border-radius: 11px;
    background: linear-gradient(135deg, #8B223D 0%, #521021 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 16px rgba(124, 29, 53, 0.28);
    flex-shrink: 0;
}

.el-brand-name {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--el-ink);
    letter-spacing: 0.01em;
    line-height: 1.1;
}

.el-brand-sub {
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--el-ink-muted);
}

.el-topbar-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.44rem 0.95rem;
    border-radius: 999px;
    background: var(--el-brand-soft);
    border: 1px solid var(--el-brand-border);
    color: var(--el-brand-dark);
    font-size: 0.82rem;
    font-weight: 600;
    white-space: nowrap;
}

.el-topbar-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #059669;
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.18);
}

/* ---------- Landing Hero (Full-Width Split Editorial + Preview Card) ---------- */
.el-hero-grid {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: clamp(2rem, 4vw, 4rem);
    align-items: center;
    padding: 0.75rem 0 1.5rem;
    width: 100%;
}

.el-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.42rem 0.95rem;
    border-radius: 999px;
    background: var(--el-brand-soft);
    border: 1px solid var(--el-brand-border);
    color: var(--el-brand-dark);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 1.15rem;
}

.el-eyebrow-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--el-brand);
}

.el-hero-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: clamp(2.8rem, 4.6vw, 4.4rem);
    font-weight: 700;
    line-height: 1.06;
    letter-spacing: -0.015em;
    color: var(--el-ink);
    margin: 0 0 1.15rem;
}

.el-hero-accent {
    color: var(--el-brand);
}

.el-hero-lead {
    font-size: 1.12rem;
    line-height: 1.7;
    color: var(--el-ink-secondary);
    max-width: 640px;
    margin: 0 0 1.75rem;
}

.el-metrics-row {
    display: inline-flex;
    align-items: center;
    gap: 1.4rem;
    padding: 0.95rem 1.4rem;
    background: var(--el-surface);
    border: 1px solid var(--el-border);
    border-radius: 14px;
    box-shadow: var(--el-shadow);
}

.el-metric {
    display: flex;
    flex-direction: column;
}

.el-metric-val {
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--el-ink);
}

.el-metric-lbl {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--el-ink-muted);
}

.el-metric-sep {
    width: 1px;
    height: 30px;
    background: var(--el-border);
}

/* ---------- Simulated Studio Preview Card (Crisp Dark Slate + Burgundy Accent) ---------- */
.el-preview-card {
    background: linear-gradient(160deg, #161018 0%, #0F172A 100%);
    border-radius: 20px;
    padding: 1.1rem;
    border: 1px solid #332430;
    box-shadow: 0 22px 48px rgba(15, 23, 42, 0.22);
    color: #F8FAFC;
}

.el-preview-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.8rem;
    font-size: 0.75rem;
}

.el-live-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.12);
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #FFFFFF;
}

.el-live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    animation: el-pulse 1.8s infinite;
}

.el-preview-meta {
    font-family: 'IBM Plex Mono', monospace;
    color: #CBD5E1;
}

.el-viewfinder {
    position: relative;
    height: 250px;
    border-radius: 14px;
    background:
        radial-gradient(circle at 50% 42%, rgba(225, 29, 72, 0.20), transparent 62%),
        linear-gradient(180deg, #1E1B24 0%, #0F172A 100%);
    border: 1px solid rgba(253, 164, 175, 0.22);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}

.el-corner {
    position: absolute;
    width: 15px;
    height: 15px;
    border-color: #FDA4AF;
    border-style: solid;
}
.el-tl { top: 12px; left: 12px; border-width: 2px 0 0 2px; border-radius: 3px 0 0 0; }
.el-tr { top: 12px; right: 12px; border-width: 2px 2px 0 0; border-radius: 0 3px 0 0; }
.el-bl { bottom: 64px; left: 12px; border-width: 0 0 2px 2px; border-radius: 0 0 0 3px; }
.el-br { bottom: 64px; right: 12px; border-width: 0 2px 2px 0; border-radius: 0 0 3px 0; }

.el-reticle {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 2.2rem;
}

.el-reticle-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: #E2E8F0;
    letter-spacing: 0.04em;
}

.el-preview-caption {
    position: absolute;
    left: 12px;
    right: 12px;
    bottom: 12px;
    padding: 0.65rem 0.85rem;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid rgba(253, 164, 175, 0.42);
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-size: 0.84rem;
}

.el-caption-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 0.18rem 0.5rem;
    border-radius: 5px;
    background: #FDA4AF;
    color: #1F0810;
    flex-shrink: 0;
}

.el-caption-sample {
    color: #F8FAFC;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.el-preview-audio {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-top: 0.8rem;
    padding: 0.62rem 0.85rem;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(253, 164, 175, 0.16);
}

.el-eq-bars {
    display: flex;
    align-items: center;
    gap: 3px;
    height: 18px;
}

.el-eq-bars span {
    display: block;
    width: 3px;
    border-radius: 3px;
    background: #FDA4AF;
    animation: el-eq 1.1s ease-in-out infinite;
}
.el-eq-bars span:nth-child(1) { height: 7px; animation-delay: 0.0s; }
.el-eq-bars span:nth-child(2) { height: 15px; animation-delay: 0.15s; }
.el-eq-bars span:nth-child(3) { height: 11px; animation-delay: 0.30s; }
.el-eq-bars span:nth-child(4) { height: 18px; animation-delay: 0.45s; }
.el-eq-bars span:nth-child(5) { height: 10px; animation-delay: 0.60s; }
.el-eq-bars span:nth-child(6) { height: 14px; animation-delay: 0.75s; }
.el-eq-bars span:nth-child(7) { height: 8px; animation-delay: 0.90s; }

.el-audio-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    color: #E2E8F0;
}

@keyframes el-eq {
    0%, 100% { transform: scaleY(0.55); opacity: 0.75; }
    50% { transform: scaleY(1.15); opacity: 1; }
}

@keyframes el-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.85); }
}

/* ---------- CTA Row ---------- */
.el-cta-row {
    display: flex !important;
    align-items: center !important;
    gap: 1.25rem !important;
    margin: 0.25rem 0 2.75rem !important;
    flex-wrap: wrap !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.el-cta-button button,
button.el-cta-button {
    padding: 0.9rem 1.95rem !important;
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    background: var(--el-brand) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--el-brand) !important;
    box-shadow: 0 10px 24px rgba(124, 29, 53, 0.26) !important;
    transition: transform 160ms ease, box-shadow 160ms ease, background-color 160ms ease !important;
}

.el-cta-button button:hover,
button.el-cta-button:hover {
    transform: translateY(-2px);
    background: var(--el-brand-hover) !important;
    box-shadow: 0 14px 30px rgba(124, 29, 53, 0.34) !important;
}

.el-cta-hint {
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--el-ink-secondary);
}

.el-cta-hint code {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    padding: 0.16rem 0.45rem;
    border-radius: 6px;
    background: var(--el-brand-soft);
    border: 1px solid var(--el-brand-border);
    color: var(--el-brand-dark);
}

/* ---------- Sections & Full-Width Bento Cards ---------- */
.el-section {
    margin-bottom: 2.5rem;
    width: 100%;
}

.el-section-head {
    margin-bottom: 1.25rem;
}

.el-section-kicker {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--el-brand);
    margin-bottom: 0.35rem;
}

.el-section-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--el-ink);
    margin: 0;
}

.el-bento-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.35rem;
    width: 100%;
}

.el-step-card,
.el-info-card {
    background: var(--el-surface);
    border: 1px solid var(--el-border);
    border-top: 3px solid var(--el-brand);
    border-radius: 16px;
    padding: 1.65rem;
    box-shadow: var(--el-shadow);
    transition: transform 180ms ease, box-shadow 180ms ease;
}

.el-step-card:hover {
    transform: translateY(-3px);
    box-shadow: var(--el-shadow-lg);
}

.el-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.32rem 0.7rem;
    border-radius: 8px;
    background: var(--el-brand-soft);
    border: 1px solid var(--el-brand-border);
    color: var(--el-brand-dark);
    margin-bottom: 0.95rem;
}

.el-step-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--el-ink);
    margin: 0 0 0.5rem;
}

.el-step-desc {
    font-size: 0.94rem;
    line-height: 1.62;
    color: var(--el-ink-secondary);
    margin: 0;
}

.el-bento-2 {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 1.35rem;
    width: 100%;
}

.el-card-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--el-ink);
    margin: 0 0 0.95rem;
}

.el-card-sub {
    font-size: 0.94rem;
    line-height: 1.62;
    color: var(--el-ink-secondary);
    margin: 0 0 1.1rem;
}

.el-cap-list {
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    gap: 0.9rem;
}

.el-cap-item {
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
    font-size: 0.92rem;
}

.el-cap-check {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: var(--el-brand-soft);
    border: 1px solid var(--el-brand-border);
    color: var(--el-brand-dark);
    font-weight: 700;
    font-size: 0.78rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
}

.el-cap-item strong {
    display: block;
    color: var(--el-ink);
    margin-bottom: 0.12rem;
}

.el-cap-item span {
    color: var(--el-ink-secondary);
    line-height: 1.5;
}

.el-tech-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
}

.el-tech-chip {
    background: var(--el-surface-subtle);
    border: 1px solid var(--el-border-strong);
    color: var(--el-ink);
    font-size: 0.86rem;
    font-weight: 600;
    padding: 0.46rem 0.95rem;
    border-radius: 999px;
}

/* ---------- Full-Width Transcriber Studio ---------- */
.el-studio-bar {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 1rem !important;
    width: 100% !important;
    padding: 1rem 1.4rem !important;
    margin-bottom: 1.35rem !important;
    background: var(--el-surface) !important;
    border: 1px solid var(--el-border) !important;
    border-radius: 16px !important;
    box-shadow: var(--el-shadow) !important;
}

.el-studio-heading h2 {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--el-ink);
    margin: 0;
    line-height: 1.2;
}

.el-studio-heading p {
    font-size: 0.9rem;
    color: var(--el-ink-muted);
    margin: 0.2rem 0 0;
}

.el-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.46rem 0.98rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    white-space: nowrap;
}

.el-status-pill--locked {
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FDE68A;
}

.el-status-pill--active {
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
}

.el-status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
}

.el-studio-grid {
    gap: 1.35rem !important;
    align-items: flex-start !important;
    width: 100% !important;
}

.el-camera-panel,
.el-narration-panel {
    background: var(--el-surface) !important;
    border: 1px solid var(--el-border) !important;
    border-radius: 18px !important;
    padding: 1.3rem !important;
    box-shadow: var(--el-shadow) !important;
}

.el-camera-frame {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid var(--el-border-strong) !important;
}

.el-action-bar {
    margin-top: 0.95rem !important;
    align-items: center !important;
    gap: 0.75rem !important;
}

.el-caption-box textarea {
    font-size: 1.12rem !important;
    font-weight: 600 !important;
    line-height: 1.55 !important;
    color: var(--el-ink) !important;
    background: #F8FAFC !important;
    border: 1px solid var(--el-border-strong) !important;
    border-left: 4px solid var(--el-brand) !important;
}

.el-history-box textarea,
.el-debug-log textarea {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.83rem !important;
    line-height: 1.55 !important;
    color: var(--el-ink-secondary) !important;
    background: #F8FAFC !important;
}

.el-accordion {
    border: 1px solid var(--el-border) !important;
    border-radius: 12px !important;
    background: #FFFFFF !important;
}

/* ---------- Responsive ---------- */
@media (max-width: 960px) {
    .el-hero-grid,
    .el-bento-3,
    .el-bento-2 {
        grid-template-columns: 1fr;
    }
    .el-studio-bar {
        flex-wrap: wrap !important;
    }
    .el-topbar {
        flex-wrap: wrap;
    }
}
"""

LAUNCH_KWARGS = {
    "theme": echolens_theme,
    "css": GLOBAL_CSS,
    "head": HEAD_HTML,
}


def _topbar_html() -> str:
    return """
    <header class="el-topbar">
      <div class="el-brand">
        <div class="el-brand-mark" aria-hidden="true">
          <svg width="21" height="21" viewBox="0 0 24 24" fill="none">
            <circle cx="12" cy="12" r="7.5" stroke="#FFFFFF" stroke-width="1.9"/>
            <circle cx="12" cy="12" r="2.8" fill="#FDA4AF"/>
            <path d="M19.5 8.5C20.4 9.5 21 10.7 21 12C21 13.3 20.4 14.5 19.5 15.5" stroke="#FECDD3" stroke-width="1.7" stroke-linecap="round"/>
          </svg>
        </div>
        <div>
          <div class="el-brand-name">EchoLens</div>
          <div class="el-brand-sub">Real-Time Vision-Language Audio</div>
        </div>
      </div>
      <div class="el-topbar-badge">
        <span class="el-topbar-dot"></span>
        BLIP Vision + Dual TTS
      </div>
    </header>
    """


# ----------------------------------------------------------------------
def create_app():
    with gr.Blocks(title="EchoLens — Real-Time Scene Narration", fill_width=True) as demo:
        page_state = gr.State(value="landing")

        gr.HTML(_topbar_html(), container=False, padding=False, apply_default_css=False)

        # ----- Landing page -----
        landing_group, cta_btn = build_landing_page()

        # ----- Transcriber studio -----
        transcriber_group, back_btn = build_transcriber_page()
        transcriber_group.visible = False

        # ----- Navigation -----
        def go_to_transcriber():
            return (
                gr.update(visible=False),
                gr.update(visible=True),
                "transcriber",
            )

        def go_to_landing():
            return (
                gr.update(visible=True),
                gr.update(visible=False),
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
    print("\n=== EchoLens is starting ===")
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
