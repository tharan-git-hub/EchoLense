"""EchoLens shared Gradio theme – white + velvet, two colours only."""
import gradio as gr
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes

# ----------------------------------------------------------------------
# Single custom palette: velvet wine
# ----------------------------------------------------------------------
VELVET = colors.Color(
    c50="#FDFBFB",
    c100="#F5ECEC",
    c200="#E8D0D0",
    c300="#D9A8A8",
    c400="#C47070",
    c500="#5B1A2E",   # primary velvet
    c600="#7A1F3D",   # hover
    c700="#4A1422",
    c800="#3A101A",
    c900="#2A0C12",
    c950="#1A0609",
)

# ----------------------------------------------------------------------
# Build the theme — white background, velvet for every interactive/accent role
# ----------------------------------------------------------------------
echolens_theme = (
    Base(
        primary_hue=VELVET,
        secondary_hue=VELVET,
        neutral_hue=colors.gray,       # structural grays only (borders, disabled states)
        font=fonts.GoogleFont("Inter"),
        font_mono=fonts.GoogleFont("IBM Plex Mono"),
        radius_size=sizes.radius_md,
        spacing_size=sizes.spacing_md,
    )
    .set(
        # ---------- backgrounds: pure white everywhere ----------
        background_fill_primary="#FFFFFF",
        background_fill_secondary="#FFFFFF",
        block_background_fill="#FFFFFF",
        panel_background_fill="#FFFFFF",

        # ---------- borders ----------
        border_color_primary="rgba(91,26,46,0.15)",

        # ---------- shadows ----------
        shadow_drop="0 4px 24px rgba(91,26,46,0.08)",

        # ---------- primary buttons: velvet ----------
        button_primary_background_fill="#5B1A2E",
        button_primary_background_fill_hover="#7A1F3D",
        button_primary_text_color="#FFFFFF",

        # ---------- secondary buttons: white with velvet outline ----------
        button_secondary_background_fill="#FFFFFF",
        button_secondary_background_fill_hover="#5B1A2E",
        button_secondary_text_color="#5B1A2E",
        button_secondary_text_color_hover="#FFFFFF",
        button_secondary_border_color="#5B1A2E",

        # ---------- inputs ----------
        input_background_fill="#FFFFFF",
        input_border_color="rgba(91,26,46,0.15)",
        input_border_color_focus="#5B1A2E",

        # ---------- text: velvet-tinted charcoal, no third color ----------
        body_text_color="#3A101A",
        body_text_color_subdued="rgba(91,26,46,0.55)",
    )
)

__all__ = ["echolens_theme"]