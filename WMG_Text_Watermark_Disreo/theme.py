from __future__ import annotations
from typing import Iterable
import gradio as gr
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes

class LightBlueTheme(Base):
    def __init__(
        self,
        *,
        primary_hue: colors.Color | str = colors.blue,
        secondary_hue: colors.Color | str = colors.blue,
        neutral_hue: colors.Color | str = colors.gray,
        spacing_size: sizes.Size | str = sizes.spacing_md,
        radius_size: sizes.Size | str = sizes.radius_md,
        text_size: sizes.Size | str = sizes.text_lg,
        font: fonts.Font | str | Iterable[fonts.Font | str] = (
            fonts.GoogleFont("Inter"),
            "ui-sans-serif",
            "sans-serif",
        ),
        font_mono: fonts.Font | str | Iterable[fonts.Font | str] = (
            fonts.GoogleFont("Fira Code"),
            "ui-monospace",
            "monospace",
        ),
    ):
        super().__init__(
            primary_hue=primary_hue,
            secondary_hue=secondary_hue,
            neutral_hue=neutral_hue,
            spacing_size=spacing_size,
            radius_size=radius_size,
            text_size=text_size,
            font=font,
            font_mono=font_mono,
        )
        super().set(
            body_background_fill="#F8FAFC",
            body_background_fill_dark="#0F172A",
            button_primary_background_fill="#3B82F6",
            button_primary_background_fill_hover="#2563EB",
            button_primary_text_color="#FFFFFF",
            button_primary_background_fill_dark="#4F94FC",
            slider_color="#93C5FD",
            slider_color_dark="#60A5FA",
            block_title_text_weight="600",
            block_border_width="2px",
            block_shadow="0 4px 6px -1px rgba(59, 130, 246, 0.1)",
            button_large_padding="12px 24px",
        )

        self.block_background_fill = "#FFFFFF"
        self.block_background_fill_dark = "#1E293B"
        self.block_border_color = "#E2E8F0"
        self.block_border_color_dark = "#334155"
        self.block_info_text_color = "#1E293B"
        self.block_info_text_color_dark = "#F8FAFC"
        self.block_info_text_size = "14px"
        self.block_label_background_fill = "#EFF6FF"
        self.block_label_background_fill_dark = "#0F172A"
        self.block_label_border_color = "#DBEAFE"
        self.block_label_border_color_dark = "#38BDF8"
        self.block_label_border_width = "2px"
        self.block_label_padding = "4px 12px"
        self.block_label_radius = "8px"
        self.block_label_text_color = "#1E3A8A"
        self.block_label_text_color_dark = "#BFDBFE"
        self.block_label_text_size = "14px"
        self.block_padding = "16px"
        self.block_radius = "12px"
        self.block_shadow = "0 10px 15px -3px rgba(59, 130, 246, 0.1)"
        self.block_shadow_dark = "0 4px 6px -1px rgba(15, 23, 42, 0.5)"
        self.block_title_text_color = "#0F172A"
        self.block_title_text_color_dark = "#F8FAFC"
        self.block_title_text_size = "20px"
        self.block_title_text_weight = "700"
        
        self.body_text_color = "#1E293B"
        self.body_text_color_dark = "#F8FAFC"
        self.body_text_color_subdued = "#475569"
        self.body_text_color_subdued_dark = "#CBD5E1"
        self.body_text_size = "16px"
        
        self.border_color_accent = "#DBEAFE"
        self.border_color_accent_dark = "#38BDF8"
        self.border_color_primary = "#E2E8F0"
        self.border_color_primary_dark = "#475569"
        
        self.button_cancel_background_fill = "#E2E8F0"
        self.button_cancel_background_fill_dark = "#334155"
        self.button_cancel_background_fill_hover = "#CBD5E1"
        self.button_cancel_text_color = "#1E293B"
        self.button_cancel_text_color_dark = "#F8FAFC"
        self.button_primary_border_color = "#2563EB"
        self.button_primary_border_color_dark = "#60A5FA"
        self.button_primary_text_color_hover = "#FFFFFF"
        self.button_secondary_background_fill = "#EFF6FF"
        self.button_secondary_background_fill_dark = "#0F172A"
        self.button_secondary_border_color = "#DBEAFE"
        self.button_secondary_border_color_dark = "#38BDF8"
        self.button_secondary_text_color = "#1E3A8A"
        self.button_secondary_text_color_dark = "#BFDBFE"
        
        self.input_background_fill = "#FFFFFF"
        self.input_background_fill_dark = "#1E293B"
        self.input_background_fill_disabled = "#E2E8F0"
        self.input_background_fill_disabled_dark = "#334155"
        self.input_border_color = "#E2E8F0"
        self.input_border_color_dark = "#475569"
        self.input_border_color_focus = "#3B82F6"
        self.input_border_color_focus_dark = "#60A5FA"
        self.input_text_color = "#1E293B"
        self.input_text_color_dark = "#F8FAFC"
        
        self.label_text_color = "#1E293B"
        self.label_text_color_dark = "#F8FAFC"
        self.label_text_weight = "600"
        self.link_text_color = "#3B82F6"
        self.link_text_color_hover = "#2563EB"
        
        self.panel_background_fill = "#FFFFFF"
        self.panel_background_fill_dark = "#1E293B"
        self.panel_border_color = "#E2E8F0"
        self.panel_border_color_dark = "#475569"
        self.panel_border_radius = "12px"
        self.panel_text_color = "#1E293B"
        self.panel_text_color_dark = "#F8FAFC"
        
        self.primary_hue = "#3B82F6"
        self.primary_hue_dark = "#60A5FA"
        self.secondary_hue = "#EFF6FF"
        self.secondary_hue_dark = "#0F172A"
        
        self.slider_color = "#93C5FD"
        self.slider_color_dark = "#60A5FA"
        
        self.checkbox_background_color = "#FFFFFF"
        self.checkbox_background_color_dark = "#1E293B"
        self.checkbox_border_color = "#E2E8F0"
        self.checkbox_border_color_dark = "#475569"
        self.checkbox_border_color_selected = "#3B82F6"
        self.checkbox_border_color_selected_dark = "#60A5FA"
        
        self.transition = "all 0.3s ease-in-out"