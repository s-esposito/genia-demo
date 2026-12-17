# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The app's look: 3DView's, so the page and the 3D view embedded in it read as one surface.

The page is light or dark as Gradio resolves it: the ``__theme`` URL parameter (which a
Hugging Face Space sets to the site's own), else the browser's preference, followed as it
changes. Each mode takes 3DView's theme of that name (``submodules/3DView/core/src/webview/
ui/styles.ts``, ``body[data-viewer-theme=…]``), and the embedded 3D view follows the page
(``viewer/index.html``): its viewport and panel colours, its accent, the frosted "liquid
glass" rim of its panels (the ``--glass-*`` variables, copied verbatim), its pill toggles,
its segmented control and its system font. Change them there first; this file follows. Two
differ on purpose: the accent is the blue of the method's logo, and the dark rims are fainter.

Two parts: ``TOKENS``, Gradio theme tokens (where Gradio itself resolves a component's colours,
so they reach components this file never names), each given for both modes, and ``CSS``, for
what has no token (the panel rim, the header, the toggles, the nav), which reads the palette as
CSS variables (``--demo-*``) set per mode.
"""

#: 3DView's two themes, by the role each colour plays here (its CSS variable in the comment).
PALETTES = {
    "light": dict(
        viewport="#e8e8e9",                 # --vscode-editor-background: the 3D view's ground
        panel="rgba(255, 255, 255, 0.8)",   # --vscode-editorWidget-background at 80 %
        view="#fafafa",                     # the 3D view: ``panel`` as it looks on the page
        text="#1e2436",                     # --vscode-foreground
        subdued="#5b6478",                  # --vscode-descriptionForeground
        accent="#1772d0",                   # --vscode-focusBorder / --vscode-button-background
        accent_hover="#2b86e4",             # --vscode-button-hoverBackground
        accent_text="#ffffff",              # --vscode-button-foreground
        accent_soft="rgba(23, 114, 208, 0.16)",
        secondary="rgba(220, 221, 225, 0.7)",   # --vscode-button-secondaryBackground at 70 %
        secondary_hover="#cdced3",          # --vscode-button-secondaryHoverBackground
        input="#dcdde1",                    # --vscode-input-background
        rim="rgba(154, 160, 173, 0.55)",    # panel border: --vscode-widget-border at 55 %
        menu="#ffffff",                     # --vscode-menu-background (opaque: over content)
        menu_border="#c7c9cf",              # --vscode-menu-border
        menu_selection="#e7e8ec",           # --vscode-menu-selectionBackground
        # An inner surface on a panel (a nested block, a file list): 3DView's transform-field
        # inset, the input colour at 45 %.
        surface="rgba(220, 221, 225, 0.45)",
        reflex_light=".45", reflex_dark=".6",   # the glass rim's knobs
    ),
    "dark": dict(
        viewport="#1b1b1d",
        panel="rgba(36, 36, 39, 0.8)",      # #242427 at 80 %
        view="#222225",
        text="#e1e1e1",
        subdued="#9aa0aa",
        accent="#4f9dff",
        accent_hover="#7ab5ff",
        accent_text="#06213f",
        accent_soft="rgba(79, 157, 255, 0.16)",
        secondary="rgba(58, 61, 65, 0.7)",  # #3a3d41 at 70 %
        secondary_hover="#4a4e54",
        input="rgba(255, 255, 255, 0.14)",
        rim="rgba(255, 255, 255, 0.14)",
        menu="#242427",
        menu_border="rgba(255, 255, 255, 0.16)",
        menu_selection="rgba(255, 255, 255, 0.09)",
        surface="rgba(255, 255, 255, 0.063)",
        reflex_light=".18", reflex_dark="2",
    ),
}

#: The "Extra dark" mode (a host's ``THEME_BUTTON``): dark, on black. Gradio knows two
#: modes, so this one is a class on <body> (``extra-dark``) over the dark one.
PALETTES["extra_dark"] = {**PALETTES["dark"],
    "viewport": "#000000", "view": "#000000", "panel": "rgba(14, 14, 16, 0.85)",
    "surface": "rgba(255, 255, 255, 0.04)", "menu": "#0e0e10",
    "secondary": "rgba(40, 42, 46, 0.7)", "secondary_hover": "#33363b",
    "input": "rgba(255, 255, 255, 0.10)"}


def extra_dark_css() -> str:
    """The extra-dark overrides, wherever the dark ones are set (the root, for the page's own
    ground; ``body`` and ``gradio-app``, where Gradio's dark tokens live; and ``.contain``,
    where Gradio's scoped copy of the dark rule sets them again), each above the dark rule
    it overrides: the palette's CSS variables and the Gradio tokens it feeds."""
    extra, dark = PALETTES["extra_dark"], PALETTES["dark"]
    changed = {role for role in extra if extra[role] != dark[role]}
    tokens = "".join(f"--{token.replace('_', '-')}: {extra[role]}; "
                     for token, role in _PALETTE_TOKENS.items() if role in changed)
    variables = "".join(f"--demo-{role.replace('_', '-')}: {extra[role]}; "
                        for role in sorted(changed))
    return (f"\n:root:has(> body.extra-dark), body.dark.extra-dark, body.extra-dark gradio-app, "
            f"body.extra-dark .gradio-container, body.dark.extra-dark .gradio-container .contain "
            f"{{ {variables}{tokens}}}\n")


#: One text scale, after 3DView's compact one: 12 px labels and help text, 13 px body text,
#: controls and buttons, 15 px titles. Every Gradio component sizes from these steps.
TEXT_SIZE = dict(xxs="11px", xs="11px", sm="12px", md="13px", lg="13px", xl="15px", xxl="15px")

FONT = ("-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "Arial", "sans-serif")
FONT_MONO = ("ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace")

#: Gradio tokens that take a palette colour, by the role they take.
_PALETTE_TOKENS = {
    "body_background_fill": "viewport",
    "background_fill_primary": "viewport",
    "background_fill_secondary": "surface",
    "block_background_fill": "panel",
    "panel_background_fill": "surface",
    "input_background_fill": "input",
    "border_color_primary": "menu_border",
    "border_color_accent": "accent",
    "block_border_color": "rim",
    "input_border_color_focus": "accent",
    "input_placeholder_color": "subdued",
    "body_text_color": "text",
    "body_text_color_subdued": "subdued",
    # A 3DView panel colour, so a label floating over an image stays readable.
    "block_label_background_fill": "panel",
    "block_label_text_color": "subdued",
    "block_title_text_color": "text",
    "block_info_text_color": "subdued",
    "color_accent_soft": "accent_soft",
    "button_primary_background_fill": "accent",
    "button_primary_background_fill_hover": "accent_hover",
    "button_primary_text_color": "accent_text",
    "button_secondary_background_fill": "secondary",
    "button_secondary_background_fill_hover": "secondary_hover",
    "button_secondary_text_color": "text",
    "checkbox_background_color": "input",
    "checkbox_background_color_hover": "input",
    "checkbox_background_color_focus": "input",
    "checkbox_background_color_selected": "accent",
    "checkbox_border_color_focus": "accent",
    "checkbox_border_color_selected": "accent",
    "slider_color": "accent",
    "stat_background_fill": "accent",
    "code_background_fill": "surface",
    "table_odd_background_fill": "surface",
    "table_border_color": "menu_border",
    "link_text_color": "accent",
    "link_text_color_hover": "accent_hover",
    "link_text_color_active": "accent_hover",
    "link_text_color_visited": "accent",
}
#: Gradio tokens with one value in both modes.
_FIXED_TOKENS = {
    "block_border_width": "1px",
    "input_border_color": "transparent",
    "block_label_border_width": "0px",
    "button_primary_border_color": "transparent",
    "button_primary_border_color_hover": "transparent",
    "button_secondary_border_color": "transparent",
    "button_secondary_border_color_hover": "transparent",
    "button_cancel_border_color_hover": "transparent",
    "checkbox_border_color": "transparent",
    "checkbox_border_color_hover": "transparent",
    "checkbox_label_background_fill": "transparent",
    "checkbox_label_background_fill_hover": "transparent",
    "checkbox_label_background_fill_selected": "transparent",
    "checkbox_label_border_color": "transparent",
    "table_even_background_fill": "transparent",
}

TOKENS = {
    "block_radius": "12px",
    "input_radius": "6px",
    "button_large_radius": "6px",
    "button_large_text_weight": "500",
    "button_small_text_weight": "500",
    "button_small_radius": "6px",
    "color_accent": PALETTES["light"]["accent"],   # no dark token: CSS sets the dark one
    **{name: PALETTES["light"][role] for name, role in _PALETTE_TOKENS.items()},
    **{f"{name}_dark": PALETTES["dark"][role] for name, role in _PALETTE_TOKENS.items()},
    **_FIXED_TOKENS,
    **{f"{name}_dark": value for name, value in _FIXED_TOKENS.items()},
}


def _variables(mode: str) -> str:
    """``mode``'s palette as the CSS variables ``CSS`` reads (``--demo-<role>``)."""
    palette = PALETTES[mode]
    return "".join(f"--demo-{role.replace('_', '-')}: {value}; "
                   for role, value in palette.items() if not role.startswith("reflex_"))


CSS = """
/* The palette, per mode (PALETTES), and 3DView's glass rim, verbatim (styles.ts :root,
   with each theme's reflex knobs). The rim is declared in both rules, so each mode's
   shadows are computed with its own knobs. Gradio marks dark mode on <body>; the dark rule
   matches <html> too, whose scrollbar reads the palette. */
:root {
  $LIGHT_VARS
  --glass-rim-light: #fff; --glass-rim-dark: #000;
  --glass-reflex-light: $LIGHT_REFLEX_LIGHT; --glass-reflex-dark: $LIGHT_REFLEX_DARK;
  --glass-shadow:
    inset 0 0 0 1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*10%),transparent),
    inset 1.8px 3px 0 -2px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*90%),transparent),
    inset -2px -2px 0 -2px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*80%),transparent),
    inset -3px -8px 1px -6px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*60%),transparent),
    inset -0.3px -1px 4px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*12%),transparent),
    inset -1.5px 2.5px 0 -2px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*20%),transparent),
    inset 0 3px 4px -2px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*20%),transparent),
    inset 2px -6.5px 1px -4px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*10%),transparent),
    0 1px 5px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*18%),transparent),
    0 8px 22px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*26%),transparent);
  --glass-shadow-sm:
    inset 0 0 0 1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*14%),transparent),
    inset 1px 1.5px 0 -1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*85%),transparent),
    inset -1px -1.5px 0 -1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*55%),transparent),
    inset 0 2px 3px -2px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*22%),transparent),
    0 1px 2px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*14%),transparent);
}
.dark, :root:has(> body.dark) {
  $DARK_VARS
  --color-accent: $DARK_ACCENT;
  --glass-rim-light: #fff; --glass-rim-dark: #000;
  --glass-reflex-light: $DARK_REFLEX_LIGHT; --glass-reflex-dark: $DARK_REFLEX_DARK;
  --glass-shadow:
    inset 0 0 0 1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*10%),transparent),
    inset 1.8px 3px 0 -2px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*90%),transparent),
    inset -2px -2px 0 -2px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*80%),transparent),
    inset -3px -8px 1px -6px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*60%),transparent),
    inset -0.3px -1px 4px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*12%),transparent),
    inset -1.5px 2.5px 0 -2px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*20%),transparent),
    inset 0 3px 4px -2px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*20%),transparent),
    inset 2px -6.5px 1px -4px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*10%),transparent),
    0 1px 5px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*18%),transparent),
    0 8px 22px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*26%),transparent);
  --glass-shadow-sm:
    inset 0 0 0 1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*14%),transparent),
    inset 1px 1.5px 0 -1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*85%),transparent),
    inset -1px -1.5px 0 -1px color-mix(in srgb,var(--glass-rim-light) calc(var(--glass-reflex-light)*55%),transparent),
    inset 0 2px 3px -2px color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*22%),transparent),
    0 1px 2px 0 color-mix(in srgb,var(--glass-rim-dark) calc(var(--glass-reflex-dark)*14%),transparent);
}

/* Panels: the outer blocks get 3DView's glass; a block nested in one is an inset
   surface on it, not a second rimmed panel. */
.gradio-container .block:not(.block .block):not(.hide-container):not(.bare-toggle) {
  box-shadow: var(--glass-shadow);
}
.gradio-container .block .block, .gradio-container .form .block,
.gradio-container .controls-tile .block {
  border: none; box-shadow: none; background: transparent; border-radius: 8px;
}
.gradio-container div.form { background: transparent; border: none; }
.gradio-container .table-wrap, .gradio-container .file-preview {
  background: $SURFACE; border-radius: 8px;
}
.gradio-container .grid-wrap { background: transparent; }
/* Gradio 6 pads .html-container even on gr.HTML(..., padding=False), and omits
   .hide-container on gr.Checkbox(..., container=False). `border: 0 !important` (not `none`)
   because Gradio's CSS re-serializer expands `border: none` to `border-width: medium`. */
.gradio-container .html-container { padding: 0; }
.gradio-container .block.bare-toggle {
  border: 0 !important; box-shadow: none !important; background: transparent !important;
  padding: 0 !important;
}

/* The run settings, one panel like the accordion beside them. */
.gradio-container .controls-tile {
  background: var(--block-background-fill); border: 1px solid var(--block-border-color);
  border-radius: var(--block-radius); box-shadow: var(--glass-shadow);
}

/* Buttons as 3DView's: the accent one lifts on hover, the quiet ones are glass. */
.gradio-container button.primary { font-weight: 500;
  transition: background .15s ease, transform .1s ease, box-shadow .15s ease; }
.gradio-container button.primary:hover { transform: translateY(-1px);
  box-shadow: 0 3px 12px rgba(0, 0, 0, .3); }
.gradio-container button.secondary { box-shadow: var(--glass-shadow-sm); }

/* Checkboxes as 3DView's pill toggles. */
.gradio-container input[type=checkbox] {
  appearance: none; -webkit-appearance: none; margin: 0; position: relative; flex: none;
  width: 26px; height: 15px; border-radius: 8px; border: none;
  background: $INPUT; box-shadow: var(--glass-shadow-sm); cursor: pointer;
  transition: background .18s ease;
}
.gradio-container input[type=checkbox]::before {
  content: ""; position: absolute; top: 2px; left: 2px; width: 11px; height: 11px;
  border-radius: 50%; background: $TEXT; transition: translate .2s cubic-bezier(.5,0,0,1);
}
.gradio-container input[type=checkbox]:checked {
  background-color: $ACCENT; background-image: none !important;
}
.gradio-container input[type=checkbox]:checked::before { translate: 11px 0; background: #fff; }
/* A grayed-out toggle ("Play recorded runs" with nothing recorded to play). */
.gradio-container label:has(> input[type=checkbox]:disabled) { opacity: .45; cursor: not-allowed; }
.gradio-container .play-recorded:has(input:disabled) { opacity: .6; }

/* The dropdown's list opens over the text below it, so it is opaque, like 3DView's menus. */
.gradio-container ul.options {
  background: $MENU; border: 1px solid $MENU_BORDER; border-radius: 8px; padding: 4px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, .45);
}
.gradio-container ul.options .item { border-radius: 6px; }
.gradio-container ul.options .item:hover, .gradio-container ul.options .item.active {
  background: $MENU_SELECTION;
}
/* A choice that cannot run on this machine (app.py's NOT_INSTALLED ends its label). */
.gradio-container ul.options .item[aria-label$="(not installed)"] {
  opacity: .45; pointer-events: none;
}

.run-status, .run-status p { text-align: center; }

/* The run's progress, one bar, after 3DView's sliders. */
.task-list { max-width: 560px; margin: 2px auto 0; }
.task-track { height: 4px; border-radius: 99em; background: $INPUT;
  box-shadow: var(--glass-shadow-sm); overflow: hidden; }
.task-fill { height: 100%; border-radius: 99em; background: $ACCENT; transition: width .3s ease; }

/* A section title as 3DView writes one: small, uppercase, in the secondary text colour. */
.section-title { margin: 22px 0 2px; font-size: 11px; font-weight: 600; letter-spacing: .7px;
  text-transform: uppercase; color: $SUBDUED; }
.section-title.first { margin-top: 0; }
/* Its bare block keeps the panels' rounded, clipping box, whose corner cut the first letter. */
.gradio-container .block:has(.section-title) { border-radius: 0 !important;
  overflow: visible !important; }
/* The 3D view's frame casts the panels' shadow, which its own bare block would clip. */
.gradio-container .block:has(iframe.viewer3d) { overflow: visible !important; }
/* The selected example: the accent rim 3DView gives a focused control. */
.gradio-container .scene-card.selected { border-color: $ACCENT !important;
  box-shadow: 0 0 0 1px $ACCENT, var(--glass-shadow) !important; }

/* The header: one of 3DView's glass panels, sticky over what scrolls under it. */
.app-header {
  position: sticky; top: 8px; z-index: 100;
  display: flex; align-items: center; gap: 12px; margin: 4px 0 18px; padding: 9px 12px 9px 16px;
  border-radius: 12px; border: 1px solid $RIM;
  background: $PANEL; backdrop-filter: blur(12px) saturate(1.3);
  -webkit-backdrop-filter: blur(12px) saturate(1.3); box-shadow: var(--glass-shadow);
}
.app-header-title {
  font-size: 15px; font-weight: 600; letter-spacing: .2px; color: $TEXT;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.app-header-brand { display: flex; align-items: center; gap: 10px; min-width: 0; overflow: hidden; }
/* Header layout: Gradio stretches every block in a row (`.block {width: 100%}` and
   `.row > * {flex-grow: 1 !important}`), so both are undone for the header's halves. */
/* One line where both fit; else the modes wrap under the title. */
.gradio-container .app-header { flex-wrap: wrap !important; row-gap: 8px; }
.gradio-container .app-header > *, .gradio-container .app-header .app-header-nav,
.gradio-container .app-header-nav > * { width: auto !important; min-width: 0 !important; }
.gradio-container .app-header > * { flex: 0 1 auto !important; }
.gradio-container .app-header-nav > * { flex: 0 0 auto !important; }
/* The method's links (``method.LINKS``), on the right: pill buttons, an icon and a label. */
.gradio-container .app-header .app-header-nav {
  margin-left: auto; display: flex; flex-wrap: nowrap; align-items: center;
}
.header-links { display: flex; gap: 8px; align-items: center; }
.header-links a.header-link {
  display: inline-flex; align-items: center; gap: 7px; height: 32px; padding: 0 14px;
  border-radius: 99em; white-space: nowrap; font-size: 13px; font-weight: 600;
  line-height: 1; color: $TEXT; text-decoration: none;
  background: color-mix(in srgb, $INPUT 55%, transparent);
  box-shadow: var(--glass-shadow-sm); transition: color .15s ease, background .15s ease;
}
.header-links a.header-link:hover { color: $ACCENT;
  background: color-mix(in srgb, $TEXT 10%, transparent); }
.header-links a.header-link svg { flex: none; }
/* The theme button (``THEME_BUTTON``), a pill like the links: it names the mode it
   switches to (light -> dark -> extra dark), by the page's classes. */
.gradio-container .app-header button.theme-toggle {   /* over Gradio's own button */
  height: 32px; min-width: 0; padding: 0 14px; border-radius: 99px !important;   /* not em: font-size is 0 */
  border: none !important; font-size: 0; color: $TEXT;
  background: color-mix(in srgb, $INPUT 55%, transparent) !important;
  box-shadow: var(--glass-shadow-sm) !important;
}
.gradio-container .app-header button.theme-toggle:hover { color: $ACCENT; }
.gradio-container .app-header button.theme-toggle::after {
  content: "☾  Dark"; font-size: 13px; font-weight: 600; }
.dark .gradio-container .app-header button.theme-toggle::after,
:root:has(> body.dark) .gradio-container .app-header button.theme-toggle::after {
  content: "●  Extra dark"; }
:root:has(> body.extra-dark) .gradio-container .app-header button.theme-toggle::after {
  content: "☀  Light"; }

/* On a phone the title wraps and the header scrolls away. (Inside @media, Gradio keeps only
   its own prefixed copy of a rule: a selector must not name .gradio-container.) */
@media (max-width: 720px) {
  div.app-header.app-header { position: static; }
  .app-header .app-header-title { white-space: normal; }
  div.app-header.app-header .app-header-nav { margin-left: 0 !important; max-width: 100%; }
}
/* Below 900 px the links are icons only (their label kept for screen readers), so they stay
   on the title's line. */
@media (max-width: 900px) {
  .header-links a.header-link { padding: 0 9px; }
  .header-links a.header-link span { position: absolute; width: 1px; height: 1px;
    overflow: hidden; clip: rect(0 0 0 0); }
}

/* Gradio's container hides its overflow, which would make it, not the window, what the
   sticky header, 3D view and Run button stick in: "clip" cuts the same without that. */
.gradio-container { overflow: clip !important; }

/* Scrollbars as 3DView's: a thin pill toned with the text colour, on no track. */
html { scrollbar-width: thin;
  scrollbar-color: color-mix(in srgb, $TEXT 22%, transparent) transparent; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track, ::-webkit-scrollbar-corner { background: transparent; }
::-webkit-scrollbar-thumb { border: 2px solid transparent;
  background-color: color-mix(in srgb, $TEXT 22%, transparent);
  background-clip: content-box; border-radius: 99em; }
::-webkit-scrollbar-thumb:hover { background-color: color-mix(in srgb, $TEXT 38%, transparent);
  background-clip: content-box; }

/* Gradio's footer: "Use via API" and its Settings are not for visitors (the mode follows the
   browser, or the Space's site). */
footer { display: none !important; }

.app-credits, .app-credits p { font-size: 11px; color: $SUBDUED; text-align: center;
  margin-top: 18px; }
.app-credits a { color: $SUBDUED; text-decoration: underline; text-underline-offset: 2px; }
.app-credits a:hover { color: $TEXT; }
"""
CSS = (CSS.replace("$LIGHT_VARS", _variables("light")).replace("$DARK_VARS", _variables("dark"))
       .replace("$DARK_ACCENT", PALETTES["dark"]["accent"]))
for _mode in PALETTES:
    for _knob in ("reflex_light", "reflex_dark"):
        CSS = CSS.replace(f"${_mode.upper()}_{_knob.upper()}", PALETTES[_mode][_knob])
for _role in sorted(PALETTES["dark"], key=len, reverse=True):   # MENU_BORDER before MENU
    CSS = CSS.replace(f"${_role.upper()}", f"var(--demo-{_role.replace('_', '-')})")
CSS += extra_dark_css()
