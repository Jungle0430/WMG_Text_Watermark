"""
前端主题：靛蓝（主色）+ 朱砂（仅用于“检测到水印”的印章）+ 冷白纸色背景。
不加载任何在线字体，优先使用系统中文字体，国内外网络环境下都能正常显示。
"""
from __future__ import annotations

from typing import Iterable

from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes

INDIGO = colors.Color(
    name="indigo_dye",
    c50="#EEF2F8", c100="#DCE4F0", c200="#B9C8E0", c300="#8FA6CA", c400="#5F7FAE", c500="#3D6096",
    c600="#2B4C7E", c700="#223E68", c800="#1B3153", c900="#15263F", c950="#0E1A2C",
)
INK = colors.Color(
    name="ink_slate",
    c50="#F6F7F9", c100="#EDF0F4", c200="#D9DEE7", c300="#BCC4D1", c400="#8D97A8", c500="#6B7485",
    c600="#525A69", c700="#3D4452", c800="#2A303B", c900="#1C2433", c950="#121822",
)

SANS = ("Noto Sans SC", "Noto Sans CJK SC", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Source Han Sans SC",
        "ui-sans-serif", "system-ui", "sans-serif")
MONO = ("JetBrains Mono", "Cascadia Mono", "SF Mono", "Consolas", "ui-monospace", "monospace")


class DisreoTheme(Base):
    def __init__(
        self,
        *,
        primary_hue: colors.Color | str = INDIGO,
        secondary_hue: colors.Color | str = INDIGO,
        neutral_hue: colors.Color | str = INK,
        spacing_size: sizes.Size | str = sizes.spacing_md,
        radius_size: sizes.Size | str = sizes.radius_sm,
        text_size: sizes.Size | str = sizes.text_md,
        font: fonts.Font | str | Iterable[fonts.Font | str] = SANS,
        font_mono: fonts.Font | str | Iterable[fonts.Font | str] = MONO,
    ):
        super().__init__(primary_hue=primary_hue, secondary_hue=secondary_hue, neutral_hue=neutral_hue,
                         spacing_size=spacing_size, radius_size=radius_size, text_size=text_size,
                         font=font, font_mono=font_mono)
        super().set(
            body_background_fill="#F6F7F9",
            body_background_fill_dark="#121822",
            body_text_color="#1C2433",
            body_text_color_dark="#E6EAF0",
            body_text_color_subdued="#6B7485",
            body_text_color_subdued_dark="#9AA4B5",
            block_background_fill="#FFFFFF",
            block_background_fill_dark="#1A2130",
            block_border_color="#D9DEE7",
            block_border_color_dark="#2E3647",
            block_border_width="1px",
            block_shadow="none",
            block_shadow_dark="none",
            block_radius="6px",
            block_label_background_fill="#FFFFFF",
            block_label_background_fill_dark="#1A2130",
            block_label_text_color="#3D4452",
            block_label_text_color_dark="#BCC4D1",
            block_title_text_color="#1C2433",
            block_title_text_color_dark="#E6EAF0",
            block_title_text_weight="600",
            block_label_text_weight="500",
            input_background_fill="#FFFFFF",
            input_background_fill_dark="#121822",
            input_border_color="#D9DEE7",
            input_border_color_dark="#2E3647",
            input_border_color_focus="#2B4C7E",
            input_border_color_focus_dark="#8FA6CA",
            input_shadow="none",
            input_shadow_focus="0 0 0 2px rgba(43,76,126,0.18)",
            button_primary_background_fill="#2B4C7E",
            button_primary_background_fill_hover="#223E68",
            button_primary_background_fill_dark="#3D6096",
            button_primary_background_fill_hover_dark="#5F7FAE",
            button_primary_text_color="#FFFFFF",
            button_primary_border_color="#2B4C7E",
            button_secondary_background_fill="#FFFFFF",
            button_secondary_background_fill_hover="#EEF2F8",
            button_secondary_background_fill_dark="#1A2130",
            button_secondary_border_color="#BCC4D1",
            button_secondary_text_color="#1C2433",
            button_secondary_text_color_dark="#E6EAF0",
            button_large_padding="10px 18px",
            slider_color="#2B4C7E",
            slider_color_dark="#8FA6CA",
            checkbox_background_color_selected="#2B4C7E",
            checkbox_border_color="#8D97A8",
            checkbox_border_color_dark="#6B7485",
            checkbox_border_color_selected="#2B4C7E",
            checkbox_border_width="1.5px",
            button_border_width="1px",
            color_accent_soft="#EEF2F8",
            color_accent_soft_dark="#1B3153",
            link_text_color="#2B4C7E",
            link_text_color_dark="#8FA6CA",
        )


# 兼容旧名称
LightBlueTheme = DisreoTheme


CSS = """
footer { display: none !important; }
.gradio-container { max-width: 1320px !important; margin: 0 auto !important; }

/* ---------- 页头 ---------- */
#wm-header { display: flex; align-items: flex-end; justify-content: space-between; gap: 24px;
             padding: 18px 4px 14px; border-bottom: 1px solid var(--wm-line); margin-bottom: 6px; flex-wrap: wrap; }
#wm-header h1 { font-family: "Noto Serif SC", "Noto Serif CJK SC", "Songti SC", "STSong", "SimSun", serif; font-weight: 700;
                font-size: 28px; letter-spacing: 0.04em; margin: 0; color: var(--wm-ink); line-height: 1.25; }
#wm-header .wm-sub { margin: 4px 0 0; color: var(--wm-muted); font-size: 14px; }
#wm-header dl { display: grid; grid-template-columns: auto auto; gap: 2px 12px; margin: 0; font-size: 13px; }
#wm-header dt { color: var(--wm-muted); text-align: right; }
#wm-header dd { margin: 0; color: var(--wm-ink); font-weight: 600; }

:root { --wm-ink: #1C2433; --wm-muted: #6B7485; --wm-line: #D9DEE7; --wm-paper: #FFFFFF; --wm-indigo: #2B4C7E;
        --wm-indigo-soft: #EEF2F8; --wm-seal: #B5322B; --wm-amber: #C26A00; --wm-ok: #2E7D4F; }
.dark { --wm-ink: #E6EAF0; --wm-muted: #9AA4B5; --wm-line: #2E3647; --wm-paper: #1A2130; --wm-indigo: #8FA6CA;
        --wm-indigo-soft: #1B3153; --wm-seal: #E0645C; --wm-amber: #F0A140; --wm-ok: #6BC28F; }

/* ---------- 左侧参数栏 ---------- */
.wm-rail .wm-section-title { font-weight: 600; font-size: 14px; color: var(--wm-ink); margin: 6px 0 -4px; }
.wm-msg-status { font-size: 13px; line-height: 1.5; padding: 2px 4px; }
.wm-msg-status .ok { color: var(--wm-ok); }
.wm-msg-status .info { color: var(--wm-indigo); }
.wm-msg-status .error { color: var(--wm-seal); font-weight: 600; }
#wm-message textarea, #wm-message input, #wm-reference input, #wm-reference textarea {
    font-family: "JetBrains Mono", "Cascadia Mono", "SF Mono", Consolas, ui-monospace, monospace !important;
    letter-spacing: 0.08em; }

/* ---------- 结果面板 ---------- */
.wm-result { color: var(--wm-ink); font-size: 14px; line-height: 1.6; }
.wm-result .wm-empty { color: var(--wm-muted); padding: 18px 2px; }
.wm-result h3 { font-size: 15px; font-weight: 600; margin: 14px 0 8px; color: var(--wm-ink); }
.wm-params { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 0;
             border: 1px solid var(--wm-line); border-radius: 6px; overflow: hidden; }
.wm-params div { padding: 7px 12px; border-right: 1px solid var(--wm-line); border-bottom: 1px solid var(--wm-line);
                 margin-right: -1px; margin-bottom: -1px; }
.wm-params span { display: block; font-size: 12px; color: var(--wm-muted); }
.wm-params b { display: block; font-weight: 600; font-size: 15px; font-variant-numeric: tabular-nums;
               overflow-wrap: anywhere; }

/* 比特带：每个字节内各行上下对齐，整块一起换行 */
.wm-ribbon { display: flex; gap: 12px; align-items: flex-start; }
.wm-labels { display: grid; gap: 4px; padding-top: 1px; flex: none; }
.wm-labels span { height: 26px; line-height: 26px; font-size: 13px; color: var(--wm-muted); white-space: nowrap; }
.wm-bytes { display: flex; flex-wrap: wrap; gap: 10px 12px; }
.wm-byte { display: grid; gap: 4px; }
.wm-line { display: flex; gap: 2px; }
.wm-bit { display: inline-grid; place-items: center; width: 20px; height: 26px; border-radius: 3px;
          font-family: "JetBrains Mono", "Cascadia Mono", Consolas, ui-monospace, monospace; font-size: 13px;
          font-weight: 600; font-style: normal; border: 1.5px solid var(--wm-indigo); }
.wm-bit.b1 { background: var(--wm-indigo); color: #FFFFFF; }
.dark .wm-bit.b1 { color: #121822; }
.wm-bit.b0 { background: transparent; color: var(--wm-indigo); }
.wm-bit.miss { border-color: var(--wm-amber); border-style: dashed; color: var(--wm-amber); background: transparent;
               box-shadow: inset 0 -3px 0 var(--wm-amber); }
.wm-hex { display: flex; flex-wrap: wrap; gap: 4px 20px; margin-top: 6px; font-size: 12px; color: var(--wm-muted);
          font-family: "JetBrains Mono", Consolas, ui-monospace, monospace; }
.wm-acc { font-size: 13px; color: var(--wm-muted); margin-top: 6px; }
.wm-acc b { color: var(--wm-ink); font-size: 15px; }
.wm-acc .bad { color: var(--wm-amber); }

/* 印章式结论 */
.wm-verdict { display: flex; gap: 18px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
.wm-seal { width: 84px; height: 84px; flex: none; display: grid; place-items: center; transform: rotate(-4deg);
           border: 3px double var(--wm-seal); color: var(--wm-seal); border-radius: 4px; text-align: center;
           font-family: "Noto Serif SC", "Noto Serif CJK SC", "Songti SC", "STSong", "SimSun", serif; font-weight: 700;
           font-size: 17px; line-height: 1.25; letter-spacing: 0.1em; }
.wm-seal.weak { border-color: var(--wm-amber); color: var(--wm-amber); border-style: dashed; transform: rotate(-2deg); }
.wm-seal.off { border-color: var(--wm-muted); color: var(--wm-muted); transform: none; border-style: dashed; }
.wm-stats { display: grid; grid-template-columns: auto auto; gap: 2px 14px; font-size: 13px; }
.wm-stats span { color: var(--wm-muted); }
.wm-stats b { font-variant-numeric: tabular-nums; font-weight: 600; }
.wm-notes { margin: 10px 0 0; padding-left: 18px; color: var(--wm-muted); font-size: 13px; }

/* 符号明细表 */
.wm-table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
.wm-table th, .wm-table td { border-bottom: 1px solid var(--wm-line); padding: 6px 8px; text-align: left; }
.wm-table th { color: var(--wm-muted); font-weight: 500; }
.wm-table td.mono { font-family: "JetBrains Mono", Consolas, ui-monospace, monospace; }
.wm-error { color: var(--wm-seal); font-weight: 600; padding: 12px 0; }

@media (max-width: 720px) {
  #wm-header h1 { font-size: 22px; }
  #wm-header dl { grid-template-columns: auto auto; }
  .wm-bit { width: 17px; height: 23px; font-size: 12px; }
  .wm-labels span { height: 23px; line-height: 23px; }
}
"""
