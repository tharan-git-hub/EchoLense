"""EchoLens shared Gradio theme – crisp Slate, White & Rich Burgundy SaaS palette."""
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes

# ----------------------------------------------------------------------
# Brand palette: Rich Burgundy
# ----------------------------------------------------------------------
BURGUNDY = colors.Color(
    c50="#FDF2F4",
    c100="#FCE7EB",
    c200="#F8D0D8",
    c300="#F2A9B8",
    c400="#E6738D",
    c500="#9E2A48",
    c600="#7C1D35",   # primary burgundy
    c700="#641428",   # hover
    c800="#521021",
    c900="#3D0B18",
    c950="#26050D",
)

# Shared surface/text constants applied to BOTH light and *_dark tokens
# so OS dark-mode never creates mismatched contrast in Gradio containers.
_BG_PAGE = "#F8FAFC"
_BG_SURFACE = "#FFFFFF"
_BG_SOFT = "#F1F5F9"
_TEXT_PRIMARY = "#0F172A"
_TEXT_SECONDARY = "#334155"
_TEXT_SUBDUED = "#475569"
_BORDER = "#E2E8F0"
_BORDER_STRONG = "#CBD5E1"
_ACCENT = "#7C1D35"
_ACCENT_HOVER = "#641428"
_ACCENT_SOFT = "#FDF2F4"

echolens_theme = (
    Base(
        primary_hue=BURGUNDY,
        secondary_hue=BURGUNDY,
        neutral_hue=colors.slate,
        font=fonts.GoogleFont("Inter"),
        font_mono=fonts.GoogleFont("IBM Plex Mono"),
        radius_size=sizes.radius_lg,
        spacing_size=sizes.spacing_md,
    )
    .set(
        # ---------- Page & block surfaces (light + dark unified) ----------
        body_background_fill=_BG_PAGE,
        body_background_fill_dark=_BG_PAGE,
        background_fill_primary=_BG_PAGE,
        background_fill_primary_dark=_BG_PAGE,
        background_fill_secondary=_BG_SOFT,
        background_fill_secondary_dark=_BG_SOFT,
        block_background_fill=_BG_SURFACE,
        block_background_fill_dark=_BG_SURFACE,
        panel_background_fill=_BG_SURFACE,
        panel_background_fill_dark=_BG_SURFACE,
        color_accent=_ACCENT,
        color_accent_soft=_ACCENT_SOFT,
        color_accent_soft_dark=_ACCENT_SOFT,
        code_background_fill=_BG_SOFT,
        code_background_fill_dark=_BG_SOFT,

        # ---------- Borders & shadows ----------
        border_color_primary=_BORDER,
        border_color_primary_dark=_BORDER,
        border_color_accent=_ACCENT,
        border_color_accent_dark=_ACCENT,
        block_border_color=_BORDER,
        block_border_color_dark=_BORDER,
        block_border_width="1px",
        block_border_width_dark="1px",
        panel_border_color=_BORDER,
        panel_border_color_dark=_BORDER,
        shadow_drop="0 4px 16px rgba(15, 23, 42, 0.05)",
        shadow_drop_lg="0 12px 32px rgba(15, 23, 42, 0.08)",
        block_shadow="0 1px 3px rgba(15, 23, 42, 0.04)",
        block_shadow_dark="0 1px 3px rgba(15, 23, 42, 0.04)",

        # ---------- Typography & labels ----------
        body_text_color=_TEXT_PRIMARY,
        body_text_color_dark=_TEXT_PRIMARY,
        body_text_color_subdued=_TEXT_SUBDUED,
        body_text_color_subdued_dark=_TEXT_SUBDUED,
        block_label_background_fill=_BG_SOFT,
        block_label_background_fill_dark=_BG_SOFT,
        block_label_border_color=_BORDER,
        block_label_border_color_dark=_BORDER,
        block_label_text_color=_TEXT_SECONDARY,
        block_label_text_color_dark=_TEXT_SECONDARY,
        block_title_text_color=_TEXT_PRIMARY,
        block_title_text_color_dark=_TEXT_PRIMARY,
        block_info_text_color=_TEXT_SUBDUED,
        block_info_text_color_dark=_TEXT_SUBDUED,
        accordion_text_color=_TEXT_PRIMARY,
        accordion_text_color_dark=_TEXT_PRIMARY,

        # ---------- Primary buttons ----------
        button_primary_background_fill=_ACCENT,
        button_primary_background_fill_dark=_ACCENT,
        button_primary_background_fill_hover=_ACCENT_HOVER,
        button_primary_background_fill_hover_dark=_ACCENT_HOVER,
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_primary_text_color_hover="#FFFFFF",
        button_primary_text_color_hover_dark="#FFFFFF",
        button_primary_border_color=_ACCENT,
        button_primary_border_color_dark=_ACCENT,

        # ---------- Secondary buttons ----------
        button_secondary_background_fill=_BG_SURFACE,
        button_secondary_background_fill_dark=_BG_SURFACE,
        button_secondary_background_fill_hover=_BG_SOFT,
        button_secondary_background_fill_hover_dark=_BG_SOFT,
        button_secondary_text_color=_TEXT_PRIMARY,
        button_secondary_text_color_dark=_TEXT_PRIMARY,
        button_secondary_text_color_hover=_TEXT_PRIMARY,
        button_secondary_text_color_hover_dark=_TEXT_PRIMARY,
        button_secondary_border_color=_BORDER_STRONG,
        button_secondary_border_color_dark=_BORDER_STRONG,
        button_secondary_border_color_hover=_ACCENT,
        button_secondary_border_color_hover_dark=_ACCENT,

        # ---------- Form inputs, sliders & checkboxes ----------
        input_background_fill=_BG_SURFACE,
        input_background_fill_dark=_BG_SURFACE,
        input_background_fill_focus=_BG_SURFACE,
        input_background_fill_focus_dark=_BG_SURFACE,
        input_background_fill_hover=_BG_SURFACE,
        input_background_fill_hover_dark=_BG_SURFACE,
        input_border_color=_BORDER_STRONG,
        input_border_color_dark=_BORDER_STRONG,
        input_border_color_focus=_ACCENT,
        input_border_color_focus_dark=_ACCENT,
        input_placeholder_color="#64748B",
        input_placeholder_color_dark="#64748B",
        slider_color=_ACCENT,
        slider_color_dark=_ACCENT,
        checkbox_background_color=_BG_SURFACE,
        checkbox_background_color_dark=_BG_SURFACE,
        checkbox_background_color_selected=_ACCENT,
        checkbox_background_color_selected_dark=_ACCENT,
        checkbox_border_color=_BORDER_STRONG,
        checkbox_border_color_dark=_BORDER_STRONG,
        checkbox_border_color_selected=_ACCENT,
        checkbox_border_color_selected_dark=_ACCENT,
        checkbox_label_background_fill=_BG_SURFACE,
        checkbox_label_background_fill_dark=_BG_SURFACE,
        checkbox_label_background_fill_hover=_BG_SOFT,
        checkbox_label_background_fill_hover_dark=_BG_SOFT,
        checkbox_label_border_color=_BORDER_STRONG,
        checkbox_label_border_color_dark=_BORDER_STRONG,
        checkbox_label_text_color=_TEXT_PRIMARY,
        checkbox_label_text_color_dark=_TEXT_PRIMARY,
    )
)

__all__ = ["echolens_theme"]
