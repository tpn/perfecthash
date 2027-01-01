# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Deterministic phase and swimlane SVG diagrams for the Developer Guide."""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

from .._repo import resolve_repo_root

SANS_STACK = (
    "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, "
    "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
)
MONO_STACK = (
    "'Comic Mono NF', 'Comic Mono', ui-monospace, "
    "SFMono-Regular, Menlo, Consolas, monospace"
)

VALID_ACCENTS = frozenset({"blue", "green", "amber", "violet", "teal"})


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _est_text_px(
    text: str, font_size: float, *, mono: bool = False, bold: bool = False
) -> float:
    if mono:
        return len(text) * font_size * 0.625
    factor = 0.585 if bold else 0.545
    width = 0.0
    for ch in text:
        if ch in "ilI.,:;|!'` ":
            width += font_size * 0.31
        elif ch in "MW@%":
            width += font_size * 0.84
        elif ch.isupper():
            width += font_size * 0.66
        else:
            width += font_size * factor
    return width


def _assert_fits(
    text: str,
    max_px: float,
    font_size: float,
    *,
    mono: bool = False,
    bold: bool = False,
    context: str = "",
) -> None:
    est = _est_text_px(text, font_size, mono=mono, bold=bold)
    if est > max_px:
        raise ValueError(
            f"Diagram text overflow in {context or 'node'}: {text!r} "
            f"estimated {est:.1f}px > budget {max_px:.1f}px"
        )


@dataclass(frozen=True)
class Badge:
    label: str
    accent: str


@dataclass(frozen=True)
class LaneSpec:
    title: str
    subtitle: str
    accent: str
    width: float


class SvgBuilder:
    """Minimal geometry-checked SVG builder using theme CSS custom properties."""

    def __init__(
        self, *, diagram_id: str, width: float, height: float, title: str, desc: str
    ) -> None:
        self.diagram_id = diagram_id
        self.width = width
        self.height = height
        self.title = title
        self.desc = desc
        self.elements: list[str] = []

    def add(self, element: str) -> None:
        self.elements.append(element)

    def card_height(
        self,
        *,
        has_kicker: bool = False,
        has_code: bool = False,
        num_lines: int = 0,
        compact: bool = False,
    ) -> float:
        if compact and not has_kicker and not has_code and num_lines == 0:
            return 48.0
        h = 38.0
        if has_kicker:
            h += 17.0
        if has_code:
            h += 20.5
        if num_lines:
            h += 6.0 + num_lines * 18.0
        return h + 10.0

    def draw_card(
        self,
        *,
        x: float,
        y: float,
        w: float,
        accent: str,
        title: str,
        code: str | None = None,
        lines: tuple[str, ...] | list[str] = (),
        badges: tuple[Badge, ...] | list[Badge] = (),
        kicker: str | None = None,
        kicker_accent: str | None = None,
        compact: bool = False,
        mobile: bool = False,
        h_override: float | None = None,
    ) -> float:
        if accent not in VALID_ACCENTS:
            raise ValueError(f"Unknown diagram accent: {accent!r}")
        h = (
            h_override
            if h_override is not None
            else self.card_height(
                has_kicker=kicker is not None,
                has_code=code is not None,
                num_lines=len(lines),
                compact=compact,
            )
        )
        if x < 0 or y < 0 or x + w > self.width + 0.1 or y + h > self.height + 0.1:
            raise ValueError(
                f"Card {title!r} in {self.diagram_id} out of bounds: "
                f"({x}, {y}, {w}, {h}) vs ({self.width}, {self.height})"
            )

        rx = 7.0 if mobile else 8.0
        bar_x = x + 0.6
        bar_top = y + 0.6
        bar_bot = y + h - 0.6
        bar_right = x + 6.8

        parts = [
            f'    <g data-node="{_esc(title)}">',
            (
                f'      <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"'
                f' rx="{rx:.1f}" fill="var(--ph-diag-card-bg, #131b26)"'
                f' stroke="var(--ph-diag-{accent}-border, #38bdf8)"'
                ' stroke-width="1.35"/>'
            ),
            (
                f'      <path d="M {bar_right:.1f} {bar_top:.1f} H {x + 5.5:.1f} '
                f"Q {bar_x:.1f} {bar_top:.1f} {bar_x:.1f} {bar_top + 5.8:.1f} "
                f"V {bar_bot - 5.8:.1f} "
                f"Q {bar_x:.1f} {bar_bot:.1f} {x + 5.5:.1f} {bar_bot:.1f} "
                f'H {bar_right:.1f} Z" '
                f'fill="var(--ph-diag-{accent}-bar, #38bdf8)"/>'
            ),
        ]

        pad_left = 17.0 if mobile else 19.0
        pad_right = 13.0 if mobile else 15.0
        inner_w = w - pad_left - pad_right

        badge_left_edge = x + w - pad_right
        if badges:
            bx = x + w - pad_right
            by = y + 10.5
            for badge in reversed(badges):
                if badge.accent not in VALID_ACCENTS:
                    raise ValueError(f"Unknown badge accent: {badge.accent!r}")
                bw = max(56.0, _est_text_px(badge.label, 11.2, bold=True) + 20.0)
                bx -= bw
                parts.append(
                    f'      <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}"'
                    ' height="20.0" rx="10.0"'
                    f' fill="var(--ph-diag-{badge.accent}-badge-bg, #122b42)"'
                    f' stroke="var(--ph-diag-{badge.accent}-border, #38bdf8)"'
                    ' stroke-width="0.95"/>'
                )
                parts.append(
                    f'      <text x="{bx + bw / 2.0:.1f}" y="{by + 13.8:.1f}" '
                    'text-anchor="middle" font-size="11.2px" font-weight="700" '
                    f'fill="var(--ph-diag-{badge.accent}-badge-ink, #7dd3fc)">'
                    f"{_esc(badge.label)}</text>"
                )
                bx -= 7.0
            badge_left_edge = bx + 7.0

        tx = x + pad_left
        cursor_y = y + (19.0 if mobile else 20.0)

        if kicker is not None:
            k_acc = kicker_accent or accent
            k_budget = (badge_left_edge - tx - 8.0) if badges else inner_w
            _assert_fits(
                kicker,
                k_budget,
                11.0,
                bold=True,
                context=f"{self.diagram_id}:{title}:kicker",
            )
            parts.append(
                f'      <text x="{tx:.1f}" y="{cursor_y:.1f}" font-size="11.0px" '
                f'font-weight="700" fill="var(--ph-diag-{k_acc}-badge-ink, #7dd3fc)">'
                f"{_esc(kicker)}</text>"
            )
            cursor_y += 18.0

        title_size = 13.4 if mobile else (13.8 if compact else 14.6)
        if compact and not kicker and not code and not lines:
            title_y = y + h / 2.0 + 4.8
        else:
            title_y = cursor_y + (5.5 if kicker is None else 1.5)
        title_budget = (
            (badge_left_edge - tx - 10.0) if (badges and kicker is None) else inner_w
        )
        _assert_fits(
            title,
            title_budget,
            title_size,
            bold=True,
            context=f"{self.diagram_id}:{title}:title",
        )
        parts.append(
            f'      <text x="{tx:.1f}" y="{title_y:.1f}" font-size="{title_size:.1f}px"'
            ' font-weight="700" fill="var(--ph-diag-ink,'
            f' #f0f6fc)">{_esc(title)}</text>'
        )
        cursor_y = title_y

        if code is not None:
            code_size = 11.2 if mobile else 12.1
            cursor_y += 20.0
            _assert_fits(
                code,
                inner_w,
                code_size,
                mono=True,
                bold=True,
                context=f"{self.diagram_id}:{title}:code",
            )
            parts.append(
                f'      <text x="{tx:.1f}" y="{cursor_y:.1f}" '
                f'font-family="{_esc(MONO_STACK)}" font-size="{code_size:.1f}px" '
                f'font-weight="700" fill="var(--ph-diag-{accent}-code, #7dd3fc)">'
                f"{_esc(code)}</text>"
            )

        if lines:
            line_size = 11.8 if mobile else 12.6
            cursor_y += 20.5 if code is not None else 21.0
            for idx, line in enumerate(lines):
                if idx > 0:
                    cursor_y += 17.8
                _assert_fits(
                    line,
                    inner_w,
                    line_size,
                    context=f"{self.diagram_id}:{title}:line{idx}",
                )
                parts.append(
                    f'      <text x="{tx:.1f}" y="{cursor_y:.1f}"'
                    f' font-size="{line_size:.1f}px" fill="var(--ph-diag-prose,'
                    f' #b3c1d1)">{_esc(line)}</text>'
                )

        parts.append("    </g>")
        self.add("\n".join(parts))
        return y + h

    def draw_swimlane_frame(
        self,
        lanes: list[LaneSpec],
        *,
        x0: float = 20.0,
        y0: float = 16.0,
        header_h: float = 56.0,
        body_bottom: float,
    ) -> list[tuple[float, float, float]]:
        """Draw tinted actor columns and return (lane_x, lane_w, center_x) per lane."""
        total_w = sum(lane.width for lane in lanes)
        y_hdr_bot = y0 + header_h
        r = 10.0
        coords: list[tuple[float, float, float]] = []
        cx_cursor = x0
        n = len(lanes)

        for idx, lane in enumerate(lanes):
            lx = cx_cursor
            lw = lane.width
            rx_edge = lx + lw
            coords.append((lx, lw, lx + lw / 2.0))
            is_first = idx == 0
            is_last = idx == n - 1

            # Body path
            if is_first and is_last:
                body_path = (
                    f"M {lx:.1f} {y_hdr_bot:.1f} H {rx_edge:.1f} V"
                    f" {body_bottom - r:.1f} Q {rx_edge:.1f} {body_bottom:.1f}"
                    f" {rx_edge - r:.1f} {body_bottom:.1f} H {lx + r:.1f} Q {lx:.1f}"
                    f" {body_bottom:.1f} {lx:.1f} {body_bottom - r:.1f} Z"
                )
            elif is_first:
                body_path = (
                    f"M {lx:.1f} {y_hdr_bot:.1f} H {rx_edge:.1f} V {body_bottom:.1f} H"
                    f" {lx + r:.1f} Q {lx:.1f} {body_bottom:.1f} {lx:.1f}"
                    f" {body_bottom - r:.1f} Z"
                )
            elif is_last:
                body_path = (
                    f"M {lx:.1f} {y_hdr_bot:.1f} H {rx_edge:.1f} V"
                    f" {body_bottom - r:.1f} Q {rx_edge:.1f} {body_bottom:.1f}"
                    f" {rx_edge - r:.1f} {body_bottom:.1f} H {lx:.1f} Z"
                )
            else:
                body_path = (
                    f"M {lx:.1f} {y_hdr_bot:.1f} H {rx_edge:.1f} "
                    f"V {body_bottom:.1f} H {lx:.1f} Z"
                )
            self.add(
                f'    <path d="{body_path}" '
                f'fill="var(--ph-diag-{lane.accent}-lane, #0f1824)"/>'
            )

            # Header path
            if is_first and is_last:
                hdr_path = (
                    f"M {lx + r:.1f} {y0:.1f} H {rx_edge - r:.1f} "
                    f"Q {rx_edge:.1f} {y0:.1f} {rx_edge:.1f} {y0 + r:.1f} "
                    f"V {y_hdr_bot:.1f} H {lx:.1f} V {y0 + r:.1f} "
                    f"Q {lx:.1f} {y0:.1f} {lx + r:.1f} {y0:.1f} Z"
                )
            elif is_first:
                hdr_path = (
                    f"M {lx + r:.1f} {y0:.1f} H {rx_edge:.1f} V {y_hdr_bot:.1f} H"
                    f" {lx:.1f} V {y0 + r:.1f} Q {lx:.1f} {y0:.1f} {lx + r:.1f}"
                    f" {y0:.1f} Z"
                )
            elif is_last:
                hdr_path = (
                    f"M {lx:.1f} {y0:.1f} H {rx_edge - r:.1f} "
                    f"Q {rx_edge:.1f} {y0:.1f} {rx_edge:.1f} {y0 + r:.1f} "
                    f"V {y_hdr_bot:.1f} H {lx:.1f} Z"
                )
            else:
                hdr_path = (
                    f"M {lx:.1f} {y0:.1f} H {rx_edge:.1f} "
                    f"V {y_hdr_bot:.1f} H {lx:.1f} Z"
                )
            self.add(
                f'    <path d="{hdr_path}" '
                f'fill="var(--ph-diag-{lane.accent}-hdr, #132539)"/>'
            )
            # Subtle top accent bar inside each lane header
            self.add(
                f'    <line x1="{lx + (8 if is_first else 2):.1f}" y1="{y0 + 1.5:.1f}"'
                f' x2="{rx_edge - (8 if is_last else 2):.1f}" y2="{y0 + 1.5:.1f}"'
                f' stroke="var(--ph-diag-{lane.accent}-bar, #38bdf8)"'
                ' stroke-width="2.6"/>'
            )

            mid_x = lx + lw / 2.0
            _assert_fits(
                lane.title,
                lw - 18.0,
                15.2,
                bold=True,
                context=f"{self.diagram_id}:lane:{lane.title}",
            )
            _assert_fits(
                lane.subtitle,
                lw - 18.0,
                11.4,
                context=f"{self.diagram_id}:lane:{lane.subtitle}",
            )
            self.add(
                f'    <text x="{mid_x:.1f}" y="{y0 + 25.0:.1f}" text-anchor="middle"'
                ' font-size="15.2px" font-weight="700" fill="var(--ph-diag-ink,'
                f' #f0f6fc)">{_esc(lane.title)}</text>'
            )
            self.add(
                f'    <text x="{mid_x:.1f}" y="{y0 + 43.5:.1f}" text-anchor="middle"'
                ' font-size="11.4px" font-weight="600" fill="var(--ph-diag-kicker,'
                f' #8699ae)">{_esc(lane.subtitle)}</text>'
            )
            cx_cursor = rx_edge

        for idx in range(1, n):
            div_x = coords[idx][0]
            self.add(
                f'    <line x1="{div_x:.1f}" y1="{y0:.1f}" x2="{div_x:.1f}"'
                f' y2="{body_bottom:.1f}" stroke="var(--ph-diag-divider, #1d2938)"'
                ' stroke-width="1.1"/>'
            )
        self.add(
            f'    <line x1="{x0:.1f}" y1="{y_hdr_bot:.1f}" x2="{x0 + total_w:.1f}"'
            f' y2="{y_hdr_bot:.1f}" stroke="var(--ph-diag-frame, #273446)"'
            ' stroke-width="1.2"/>'
        )
        self.add(
            f'    <rect x="{x0:.1f}" y="{y0:.1f}" width="{total_w:.1f}" '
            f'height="{body_bottom - y0:.1f}" rx="{r:.1f}" fill="none" '
            'stroke="var(--ph-diag-frame, #273446)" stroke-width="1.2"/>'
        )
        return coords

    def _arrowhead_down(self, x: float, y_tip: float) -> None:
        y_base = y_tip - 7.0
        self.add(
            f'    <polygon points="{x - 4.5:.1f},{y_base:.1f} '
            f'{x + 4.5:.1f},{y_base:.1f} {x:.1f},{y_tip:.1f}" '
            'fill="var(--ph-diag-arrow, #93a8be)"/>'
        )

    def draw_pill(
        self, cx: float, cy: float, label: str, *, mobile: bool = False
    ) -> None:
        fs = 11.1 if mobile else 11.6
        pw = max(68.0, _est_text_px(label, fs, bold=True) + 24.0)
        if cx - pw / 2.0 < 4.0 or cx + pw / 2.0 > self.width - 4.0:
            raise ValueError(
                f"Pill {label!r} in {self.diagram_id} exceeds canvas width at"
                f" cx={cx:.1f}, pw={pw:.1f}"
            )
        py = cy - 11.0
        self.add(
            f'    <rect x="{cx - pw / 2.0:.1f}" y="{py:.1f}" width="{pw:.1f}"'
            ' height="22.0" rx="11.0" fill="var(--ph-diag-pill-bg, #182332)"'
            ' stroke="var(--ph-diag-pill-border, #3a4d66)" stroke-width="1.0"/>'
        )
        self.add(
            f'    <text x="{cx:.1f}" y="{py + 15.0:.1f}" text-anchor="middle" '
            f'font-size="{fs:.1f}px" font-weight="700" '
            f'fill="var(--ph-diag-pill-ink, #e5edf6)">{_esc(label)}</text>'
        )

    def draw_vertical_arrow(
        self,
        x: float,
        y1: float,
        y2: float,
        *,
        pill: str | None = None,
        dashed: bool = False,
        mobile: bool = False,
    ) -> None:
        dash = ' stroke-dasharray="5 3.5"' if dashed else ""
        self.add(
            f'    <line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2 - 7.0:.1f}" '
            f'stroke="var(--ph-diag-arrow, #93a8be)" stroke-width="1.55"{dash}/>'
        )
        self._arrowhead_down(x, y2)
        if pill:
            self.draw_pill(x, (y1 + y2) / 2.0, pill, mobile=mobile)

    def draw_handoff_arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        pill: str | None = None,
        dashed: bool = False,
        y_mid: float | None = None,
        pill_cx: float | None = None,
    ) -> None:
        if abs(x1 - x2) < 1.0:
            self.draw_vertical_arrow(x1, y1, y2, pill=pill, dashed=dashed)
            return
        ym = y_mid if y_mid is not None else (y1 + y2 - 4.0) / 2.0
        r = min(
            7.0, abs(ym - y1) - 1.0, abs(y2 - 7.0 - ym) - 1.0, abs(x2 - x1) / 2.0 - 1.0
        )
        r = max(3.0, r)
        step = r if x2 > x1 else -r
        dash = ' stroke-dasharray="5 3.5"' if dashed else ""
        path = (
            f"M {x1:.1f} {y1:.1f} "
            f"V {ym - r:.1f} "
            f"Q {x1:.1f} {ym:.1f} {x1 + step:.1f} {ym:.1f} "
            f"H {x2 - step:.1f} "
            f"Q {x2:.1f} {ym:.1f} {x2:.1f} {ym + r:.1f} "
            f"V {y2 - 7.0:.1f}"
        )
        self.add(
            f'    <path d="{path}" fill="none" '
            f'stroke="var(--ph-diag-arrow, #93a8be)" stroke-width="1.55"{dash}/>'
        )
        self._arrowhead_down(x2, y2)
        if pill:
            cx = pill_cx if pill_cx is not None else (x1 + x2) / 2.0
            self.draw_pill(cx, ym, pill)

    def draw_milestone(
        self, x1: float, x2: float, y: float, label: str, *, mobile: bool = False
    ) -> None:
        fs = 11.0 if mobile else 12.0
        pw = min(x2 - x1 - 16.0, max(160.0, _est_text_px(label, fs, bold=True) + 30.0))
        _assert_fits(
            label, pw - 18.0, fs, bold=True, context=f"{self.diagram_id}:milestone"
        )
        cx = (x1 + x2) / 2.0
        self.add(
            f'    <line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" '
            'stroke="var(--ph-diag-milestone-border, #3a526e)" stroke-width="1.2" '
            'stroke-dasharray="6 4"/>'
        )
        self.add(
            f'    <rect x="{cx - pw / 2.0:.1f}" y="{y - 12.0:.1f}" width="{pw:.1f}"'
            ' height="24.0" rx="12.0" fill="var(--ph-diag-milestone-bg, #14202f)"'
            ' stroke="var(--ph-diag-milestone-border, #3a526e)" stroke-width="1.0"/>'
        )
        self.add(
            f'    <text x="{cx:.1f}" y="{y + 4.2:.1f}" text-anchor="middle" '
            f'font-size="{fs:.1f}px" font-weight="700" '
            f'fill="var(--ph-diag-milestone-ink, #cde0f4)">{_esc(label)}</text>'
        )

    def render(self) -> str:
        tid = f"{self.diagram_id}-title"
        did = f"{self.diagram_id}-desc"
        body = "\n".join(self.elements)
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {int(self.width)} {int(self.height)}" '
            f'role="img" aria-labelledby="{tid} {did}">\n'
            f'  <title id="{tid}">{_esc(self.title)}</title>\n'
            f'  <desc id="{did}">{_esc(self.desc)}</desc>\n'
            f'  <rect width="{int(self.width)}" height="{int(self.height)}" rx="12" '
            'fill="var(--ph-diag-canvas, #0b1017)" '
            'stroke="var(--ph-diag-frame, #273446)" stroke-width="1.2"/>\n'
            f'  <g font-family="{_esc(SANS_STACK)}">\n'
            f"{body}\n"
            "  </g>\n"
            "</svg>"
        )


def _wrap_quarto_partial(
    *,
    diagram_id: str,
    desktop_svg: str,
    mobile_svg: str,
    caption: str,
) -> str:
    return (
        "```{=html}\n"
        "<!-- Auto-generated by perfecthash.docs.diagrams. Run `ph docs sync` after"
        " updates. -->\n"
        f'<div class="ph-diagram-wrap" data-ph-diagram="{_esc(diagram_id)}">\n'
        '  <figure class="ph-diagram-figure">\n'
        '    <div class="ph-diagram-desktop">\n'
        f"{desktop_svg}\n"
        "    </div>\n"
        '    <div class="ph-diagram-mobile">\n'
        f"{mobile_svg}\n"
        "    </div>\n"
        f'    <figcaption class="ph-diagram-caption">{_esc(caption)}</figcaption>\n'
        "  </figure>\n"
        "</div>\n"
        "```\n"
    )


def _render_mobile_stack(
    *,
    diagram_id: str,
    title: str,
    desc: str,
    steps: list[tuple[str, str, str, str | None, tuple[str, ...], str | None, bool]],
    milestone_after: dict[int, str] | None = None,
) -> str:
    """Render a 360px vertical mobile sequence of step cards and connectors."""
    milestone_after = milestone_after or {}
    probe = SvgBuilder(
        diagram_id=f"{diagram_id}-mobile",
        width=360,
        height=4000,
        title=title,
        desc=desc,
    )
    y = 14.0
    for idx, (kicker, _acc, _stitle, code, lines, arrow_pill, _dashed) in enumerate(
        steps
    ):
        ch = probe.card_height(
            has_kicker=bool(kicker), has_code=code is not None, num_lines=len(lines)
        )
        y += ch
        if idx in milestone_after:
            y += 42.0
        elif idx + 1 < len(steps):
            y += 38.0 if arrow_pill else 22.0
    total_h = int(y + 14.0)

    svg = SvgBuilder(
        diagram_id=f"{diagram_id}-mobile",
        width=360,
        height=total_h,
        title=title,
        desc=desc,
    )
    y = 14.0
    for idx, (kicker, acc, stitle, code, lines, arrow_pill, dashed) in enumerate(steps):
        bot = svg.draw_card(
            x=12.0,
            y=y,
            w=336.0,
            accent=acc,
            kicker=kicker or None,
            title=stitle,
            code=code,
            lines=lines,
            mobile=True,
        )
        if idx in milestone_after:
            svg.draw_vertical_arrow(180.0, bot, bot + 13.0, mobile=True)
            svg.draw_milestone(
                16.0, 344.0, bot + 25.0, milestone_after[idx], mobile=True
            )
            svg.draw_vertical_arrow(180.0, bot + 37.0, bot + 48.0, mobile=True)
            y = bot + 48.0
        elif idx + 1 < len(steps):
            gap = 38.0 if arrow_pill else 22.0
            svg.draw_vertical_arrow(
                180.0, bot, bot + gap, pill=arrow_pill, dashed=dashed, mobile=True
            )
            y = bot + gap
    return svg.render()


def build_dev_phases_partial() -> str:
    desktop = SvgBuilder(
        diagram_id="dev-phases-desktop",
        width=1040,
        height=924,
        title="PerfectHash end-to-end phases: CLI and online API routes",
        desc=(
            "Top-to-bottom phase map from argument parsing, key loading, and solver"
            " dispatch across CPU Chm01 and CUDA Chm02 through host verification and"
            " the split between offline memory-mapped file codegen and online RawDog or"
            " LLVM JIT compilation."
        ),
    )

    b1 = desktop.draw_card(
        x=24.0,
        y=20.0,
        w=992.0,
        accent="blue",
        title="1. Parse command-line arguments or online API parameters",
        code="PerfectHashContextTableCreateArgvW()  /  PhOnlineJitCreateTable32()",
        lines=(
            (
                "Validate algorithm, hash ID, mask or FastRange mode, concurrency, and"
                " table-create flags."
            ),
        ),
        badges=(Badge("CLI & Context", "blue"),),
    )
    desktop.draw_vertical_arrow(520.0, b1, b1 + 20.0)

    b2 = desktop.draw_card(
        x=24.0,
        y=b1 + 20.0,
        w=992.0,
        accent="blue",
        title="2. Load keys, compute key statistics, and project width",
        code="PerfectHashKeysLoad()  /  PhDownsizeKeys64()  /  PhDownsizeKeys128()",
        lines=(
            (
                "Map or copy sorted keys, verify uniqueness, and record bitmap or"
                " injective downsize state."
            ),
        ),
        badges=(Badge("PerfectHashKeys", "blue"),),
    )
    desktop.draw_vertical_arrow(520.0, b2, b2 + 20.0)

    b3 = desktop.draw_card(
        x=24.0,
        y=b2 + 20.0,
        w=992.0,
        accent="blue",
        title="3. Size hypergraph metadata and dispatch solver backend",
        code="PerfectHashTableCreate()  ->  CreatePerfectHashTableImplChm01 / Chm02",
        lines=(
            (
                "Compute GRAPH_INFO vertex and edge dimensions, allocate contexts, and"
                " choose CPU or GPU solve."
            ),
        ),
        badges=(Badge("Chm01 CPU", "green"), Badge("Chm02 CUDA", "teal")),
    )

    row4_y = b3 + 46.0
    desktop.draw_handoff_arrow(
        520.0, b3, 265.0, row4_y, pill="Chm01 (CPU pool)", y_mid=b3 + 21.0
    )
    desktop.draw_handoff_arrow(
        520.0, b3, 775.0, row4_y, pill="Chm02 (CUDA GPU)", dashed=True, y_mid=b3 + 21.0
    )

    b4_left = desktop.draw_card(
        x=24.0,
        y=row4_y,
        w=482.0,
        accent="green",
        title="4a. Solve hypergraph on CPU workers",
        code="PrepareGraphInfoChm01 -> GraphEnterSolvingLoop",
        lines=(
            "Workers race seed draws across AddKeys, IsAcyclic,",
            "and Assign (or score cache locality for best-graph).",
        ),
        badges=(Badge("Chm01", "green"),),
    )
    b4_right = desktop.draw_card(
        x=534.0,
        y=row4_y,
        w=482.0,
        accent="teal",
        title="4b. Solve on GPU and materialize winner",
        code="SolveChm02Graph -> MaterializeChm02Winner",
        lines=(
            "Run hashing, degree peel, and assignment on device,",
            "then copy the winning Assigned array back to host.",
        ),
        badges=(Badge("Chm02", "teal"),),
    )

    row5_y = max(b4_left, b4_right) + 32.0
    desktop.draw_handoff_arrow(265.0, b4_left, 520.0, row5_y, y_mid=b4_left + 15.0)
    desktop.draw_handoff_arrow(
        775.0, b4_right, 520.0, row5_y, dashed=True, y_mid=b4_right + 15.0
    )

    b5 = desktop.draw_card(
        x=24.0,
        y=row5_y,
        w=992.0,
        accent="green",
        title="5. Verify bijection and slot bounds on host",
        code="GraphVerify()  /  TABLE_INFO_ON_DISK",
        lines=(
            (
                "Re-probe every input key against Assigned or Assigned16 to confirm"
                " zero collisions."
            ),
        ),
        badges=(Badge("Host Verification", "green"),),
    )

    ms_y = b5 + 24.0
    desktop.draw_vertical_arrow(520.0, b5, ms_y - 12.0)
    desktop.draw_milestone(
        34.0,
        1006.0,
        ms_y,
        "Winning Assigned array verified in host memory: route by File I/O vs."
        " Online API",
    )

    row6_y = ms_y + 48.0
    desktop.draw_handoff_arrow(
        520.0,
        ms_y + 12.0,
        265.0,
        row6_y,
        pill="File I/O enabled (CLI)",
        y_mid=ms_y + 28.0,
    )
    desktop.draw_handoff_arrow(
        520.0,
        ms_y + 12.0,
        775.0,
        row6_y,
        pill="No File I/O (Online API)",
        y_mid=ms_y + 28.0,
    )

    b6_left = desktop.draw_card(
        x=24.0,
        y=row6_y,
        w=482.0,
        accent="amber",
        title="6a. Save memory-mapped codegen & binary files",
        code="FileWorkCallbackChm01()  ->  Save*Chm01()",
        lines=(
            "Write standalone C/C++17/Rust sources, .pht1 table,",
            "headers, CMake/MSBuild projects, and self-tests.",
        ),
        badges=(Badge("Offline CLI", "amber"),),
    )
    b6_right = desktop.draw_card(
        x=534.0,
        y=row6_y,
        w=482.0,
        accent="violet",
        title="6b. Emit specialized machine-code lookup kernel",
        code="PhOnlineJitCompileTable()  /  RawDogEmit*",
        lines=(
            "Bake seeds, shifts, masks, and table base as machine",
            "immediates into read-execute pages (or LLVM / PTX).",
        ),
        badges=(Badge("Online JIT", "violet"),),
    )

    row7_y = max(b6_left, b6_right) + 22.0
    desktop.draw_vertical_arrow(265.0, b6_left, row7_y)
    desktop.draw_vertical_arrow(775.0, b6_right, row7_y)

    desktop.draw_card(
        x=24.0,
        y=row7_y,
        w=482.0,
        accent="amber",
        title="7a. Project, .pht1 file & optional JSONL",
        compact=True,
    )
    desktop.draw_card(
        x=534.0,
        y=row7_y,
        w=482.0,
        accent="violet",
        title="7b. PhOnlineJitIndex32Batch() & LookupExact (< 1 ns)",
        compact=True,
    )

    mobile = _render_mobile_stack(
        diagram_id="dev-phases",
        title="PerfectHash end-to-end phases (mobile)",
        desc=(
            "Vertical summary of PerfectHash argument parsing, key loading, CPU/GPU"
            " solving, verification, and offline vs online outputs."
        ),
        steps=[
            (
                "CLI & Context",
                "blue",
                "1. Parse arguments or API options",
                "PerfectHashContextTableCreateArgvW()",
                ("Validate algorithm, hash ID,", "mask mode, and table flags."),
                None,
                False,
            ),
            (
                "PerfectHashKeys",
                "blue",
                "2. Load keys & project width",
                "PerfectHashKeysLoad()",
                (
                    "Map sorted keys, check uniqueness,",
                    "and downsize 64- or 128-bit keys.",
                ),
                None,
                False,
            ),
            (
                "Table Dispatch",
                "blue",
                "3. Size graph & select solver",
                "PerfectHashTableCreate()",
                ("Compute GRAPH_INFO dimensions", "and pick Chm01 CPU or Chm02 CUDA."),
                "Chm01 CPU or Chm02 CUDA",
                False,
            ),
            (
                "Chm01 CPU / Chm02 CUDA",
                "green",
                "4. Solve & materialize Assigned",
                "GraphEnterSolvingLoop / SolveChm02Graph",
                ("Peel acyclic 2-graph in parallel", "and assign vertex values."),
                None,
                False,
            ),
            (
                "Host Verification",
                "green",
                "5. Verify collision-free bijection",
                "GraphVerify()",
                ("Confirm every input key probes", "a distinct in-range slot."),
                None,
                False,
            ),
            (
                "Offline CLI (File I/O)",
                "amber",
                "6a. Save generated project & .pht1",
                "FileWorkCallbackChm01()",
                ("Write C/C++17/Rust sources,", ".pht1 table and optional JSONL."),
                "or Online API (No File I/O)",
                True,
            ),
            (
                "Online Runtime (JIT)",
                "violet",
                "6b. Compile immediate lookup code",
                "PhOnlineJitCompileTable()",
                ("Emit read-execute code pages and", "call PhOnlineJitIndex32Batch()."),
                None,
                False,
            ),
        ],
        milestone_after={4: "Verified Assigned table in host memory"},
    )

    return _wrap_quarto_partial(
        diagram_id="dev-phases",
        desktop_svg=desktop.render(),
        mobile_svg=mobile,
        caption=(
            "Both routes share key projection, hypergraph solving (Chm01 CPU or Chm02"
            " CUDA), and GraphVerify() before splitting into memory-mapped file output"
            " or in-memory JIT compilation."
        ),
    )


def build_dev_swimlane_offline_partial() -> str:
    desktop = SvgBuilder(
        diagram_id="dev-swimlane-offline-desktop",
        width=1140,
        height=1246,
        title=(
            "Offline CLI handoffs across Main thread, File work pool, and Solver"
            " workers"
        ),
        desc=(
            "Three-column actor swimlane diagram showing file preparation overlapping"
            " concurrently with multi-threaded hypergraph solving, followed by"
            " SucceededEvent, parallel save and verification, EOF truncation, and table"
            " testing."
        ),
    )
    lanes = desktop.draw_swimlane_frame(
        [
            LaneSpec("Main Thread", "Chm01.c coordinator", "blue", 366.0),
            LaneSpec("File Work Pool", "Chm01FileWork.c mmap workers", "amber", 368.0),
            LaneSpec("Solver Workers", "Graph.c threadpool", "green", 366.0),
        ],
        body_bottom=1228.0,
    )
    (x0, w0, cx0), (x1, w1, cx1), (x2, w2, cx2) = lanes
    pad = 14.0

    b1 = desktop.draw_card(
        x=x0 + pad,
        y=88.0,
        w=w0 - 2 * pad,
        accent="blue",
        title="1. Queue Prepare & Graph work",
        code="SubmitThreadpoolWork()",
        lines=(
            "Submit Prepare items for every output file,",
            "then dispatch one work item per GRAPH.",
        ),
    )

    row2_y = b1 + 64.0
    desktop.draw_handoff_arrow(
        cx0 - 44.0, b1, cx1, row2_y, pill="Prepare items", y_mid=b1 + 21.0
    )
    desktop.draw_handoff_arrow(
        cx0 + 44.0,
        b1,
        cx2,
        row2_y,
        pill="Graph work items",
        y_mid=b1 + 43.0,
        pill_cx=cx2 - 140.0,
    )

    b2_file = desktop.draw_card(
        x=x1 + pad,
        y=row2_y,
        w=w1 - 2 * pad,
        accent="amber",
        title="2a. Map files & headers",
        code="PrepareFileChm01()",
        lines=(
            "Create paths, size mappings from EofInits,",
            "and write fixed preambles concurrently.",
        ),
        badges=(Badge("Overlap", "amber"),),
    )
    b2_solve = desktop.draw_card(
        x=x2 + pad,
        y=row2_y,
        w=w2 - 2 * pad,
        accent="green",
        title="2b. Race seed draws & assign",
        code="AddKeys -> IsAcyclic -> Assign",
        lines=(
            "Loop Reset and LoadNewSeeds until acyclic,",
            "then walk peeling order to fill Assigned.",
        ),
        badges=(Badge("Parallel", "green"),),
    )

    row3_y = max(b2_file, b2_solve) + 44.0
    desktop.draw_handoff_arrow(
        cx2,
        b2_solve,
        cx0,
        row3_y,
        pill="Signal SucceededEvent",
        dashed=True,
        y_mid=row3_y - 22.0,
    )

    b3 = desktop.draw_card(
        x=x0 + pad,
        y=row3_y,
        w=w0 - 2 * pad,
        accent="blue",
        title="3. Queue Save & verify winner",
        code="GraphVerify()",
        lines=(
            "Submit one Save item per output file while",
            "verifying every key slot on Main Thread.",
        ),
    )

    row4_y = b3 + 42.0
    desktop.draw_handoff_arrow(
        cx0, b3, cx1, row4_y, pill="Save items + winning GRAPH", y_mid=b3 + 20.0
    )

    b4 = desktop.draw_card(
        x=x1 + pad,
        y=row4_y,
        w=w1 - 2 * pad,
        accent="amber",
        title="4. Write file bodies & unmap",
        code="Save*Chm01() -> UnmapFileChm01()",
        lines=(
            "Wait on per-file PrepareEvent, format body",
            "into mapped cursor, record bytes written.",
        ),
    )

    row5_y = b4 + 42.0
    desktop.draw_handoff_arrow(
        cx1, b4, cx0, row5_y, pill="Signal all SaveEvents", dashed=True, y_mid=b4 + 20.0
    )

    b5 = desktop.draw_card(
        x=x0 + pad,
        y=row5_y,
        w=w0 - 2 * pad,
        accent="blue",
        title="5. Submit Close work",
        code="SubmitThreadpoolWork() (Close)",
        lines=(
            "Check saved item statuses and dispatch",
            "one Close item per open output handle.",
        ),
    )

    row6_y = b5 + 42.0
    desktop.draw_handoff_arrow(
        cx0, b5, cx1, row6_y, pill="Close items", y_mid=b5 + 20.0
    )

    b6 = desktop.draw_card(
        x=x1 + pad,
        y=row6_y,
        w=w1 - 2 * pad,
        accent="amber",
        title="6. Truncate EOF & close handles",
        code="CloseFileChm01()",
        lines=(
            "Trim file length to NumberOfBytesWritten",
            "(or delete partial output on prior error).",
        ),
    )

    row7_y = b6 + 42.0
    desktop.draw_handoff_arrow(
        cx1, b6, cx0, row7_y, pill="Files closed", dashed=True, y_mid=b6 + 20.0
    )

    desktop.draw_card(
        x=x0 + pad,
        y=row7_y,
        w=w0 - 2 * pad,
        accent="blue",
        title="7. Test table & report result",
        code="TestPerfectHashTable()",
        lines=(
            "Probe solved table across all keys and",
            "write JSONL with --JsonOutput.",
        ),
    )

    mobile = _render_mobile_stack(
        diagram_id="dev-swimlane-offline",
        title="Offline CLI handoffs (mobile)",
        desc=(
            "Time-ordered handoffs across Main Thread, File Work Pool, and Solver"
            " Workers."
        ),
        steps=[
            (
                "Main Thread",
                "blue",
                "1. Queue Prepare & Graph work",
                "SubmitThreadpoolWork()",
                (
                    "Submit file Prepare items before",
                    "launching solver worker threads.",
                ),
                "Prepare + Graph items",
                False,
            ),
            (
                "File Work Pool (overlaps step 2b)",
                "amber",
                "2a. Create, map & write headers",
                "PrepareFileChm01()",
                ("Size mappings via EofInits and", "write preambles concurrently."),
                "Runs concurrently with Solver",
                True,
            ),
            (
                "Solver Workers",
                "green",
                "2b. Seed search, peel & Assign",
                "AddKeys -> IsAcyclic -> Assign",
                ("Workers loop seed draws until", "one solves the hypergraph."),
                "Signal SucceededEvent",
                True,
            ),
            (
                "Main Thread",
                "blue",
                "3. Submit Save & run GraphVerify",
                "GraphVerify()",
                ("Verify winning graph while file", "workers begin Save callbacks."),
                "Save items",
                False,
            ),
            (
                "File Work Pool",
                "amber",
                "4. Wait PrepareEvent & write bodies",
                "Save*Chm01() -> UnmapFileChm01()",
                ("Emit generated sources and .pht1,", "then signal all SaveEvents."),
                "Close items",
                False,
            ),
            (
                "File Work Pool -> Main Thread",
                "amber",
                "5. Truncate EOF, test & report",
                "CloseFileChm01() -> TestPerfectHashTable",
                ("Trim to NumberOfBytesWritten and", "write JSONL with --JsonOutput."),
                None,
                False,
            ),
        ],
    )

    return _wrap_quarto_partial(
        diagram_id="dev-swimlane-offline",
        desktop_svg=desktop.render(),
        mobile_svg=mobile,
        caption=(
            "Offline file creation and header mapping overlap with multi-threaded"
            " solving; each Save item waits on its own PrepareEvent before writing."
        ),
    )


def build_dev_swimlane_online_partial() -> str:
    desktop = SvgBuilder(
        diagram_id="dev-swimlane-online-desktop",
        width=1180,
        height=1274,
        title=(
            "Online JIT handoffs across Caller, Online Context, Solver Workers, and"
            " RawDog / LLVM JIT"
        ),
        desc=(
            "Four-column actor swimlane diagram showing zero-I/O online table creation,"
            " parallel hypergraph solving, in-memory retention of Assigned,"
            " RAWDOG_EMIT_SPEC construction, executable code-page emission, and direct"
            " batch lookups."
        ),
    )
    lanes = desktop.draw_swimlane_frame(
        [
            LaneSpec("Caller", "Application thread", "blue", 285.0),
            LaneSpec("Online Context", "ChmOnline01.c", "green", 285.0),
            LaneSpec("Solver Workers", "Graph.c threadpool", "teal", 285.0),
            LaneSpec("RawDog / LLVM JIT", "ChmOnline01RawDogEmit.c", "violet", 285.0),
        ],
        body_bottom=1256.0,
    )
    (x0, w0, cx0), (x1, w1, cx1), (x2, w2, cx2), (x3, w3, cx3) = lanes
    pad = 12.0

    b1 = desktop.draw_card(
        x=x0 + pad,
        y=86.0,
        w=w0 - 2 * pad,
        accent="blue",
        title="1. Request online table",
        code="PhOnlineJitCreateTable32()",
        lines=(
            "Pass in-memory key buffer,",
            "hash ID, and create flags.",
        ),
    )
    y2 = b1 + 38.0
    desktop.draw_handoff_arrow(cx0, b1, cx1, y2, pill="Keys + flags", y_mid=b1 + 17.0)

    b2 = desktop.draw_card(
        x=x1 + pad,
        y=y2,
        w=w1 - 2 * pad,
        accent="green",
        title="2. Project keys & dispatch",
        code="PerfectHashTableCreate()",
        lines=(
            "Skip file pool completely and",
            "queue one item per GRAPH.",
        ),
    )
    y3 = b2 + 38.0
    desktop.draw_handoff_arrow(
        cx1, b2, cx2, y3, pill="Graph work items", y_mid=b2 + 17.0
    )

    b3 = desktop.draw_card(
        x=x2 + pad,
        y=y3,
        w=w2 - 2 * pad,
        accent="teal",
        title="3. Solve graph in memory",
        code="GraphEnterSolvingLoop()",
        lines=(
            "Race seed draws, peel 2-graph,",
            "and populate Assigned array.",
        ),
    )
    y4 = b3 + 38.0
    desktop.draw_handoff_arrow(
        cx2, b3, cx1, y4, pill="Solved GRAPH", dashed=True, y_mid=b3 + 17.0
    )

    b4 = desktop.draw_card(
        x=x1 + pad,
        y=y4,
        w=w1 - 2 * pad,
        accent="green",
        title="4. Verify & keep resident",
        code="GraphVerify()",
        lines=(
            "Validate bijection and keep",
            "Assigned resident in memory.",
        ),
    )
    y5 = b4 + 38.0
    desktop.draw_handoff_arrow(
        cx1, b4, cx0, y5, pill="PH_ONLINE_JIT_TABLE *", dashed=True, y_mid=b4 + 17.0
    )

    b5 = desktop.draw_card(
        x=x0 + pad,
        y=y5,
        w=w0 - 2 * pad,
        accent="blue",
        title="5. Request JIT compilation",
        code="PhOnlineJitCompileTable()",
        lines=(
            "Choose backend, vector width,",
            "and max ISA ceiling.",
        ),
    )
    y6 = b5 + 38.0
    desktop.draw_handoff_arrow(
        cx0, b5, cx1, y6, pill="Compile options", y_mid=b5 + 17.0
    )

    b6 = desktop.draw_card(
        x=x1 + pad,
        y=y6,
        w=w1 - 2 * pad,
        accent="green",
        title="6. Pack constant emit spec",
        code="RawDogBuildEmitSpecFromTable",
        lines=(
            "Extract seeds, shifts, masks,",
            "and 64-bit Assigned base.",
        ),
    )
    y7 = b6 + 38.0
    desktop.draw_handoff_arrow(
        cx1, b6, cx3, y7, pill="RAWDOG_EMIT_SPEC", y_mid=b6 + 17.0
    )

    b7 = desktop.draw_card(
        x=x3 + pad,
        y=y7,
        w=w3 - 2 * pad,
        accent="violet",
        title="7. Emit & seal RX pages",
        code="RawDogFinalizeExecutableCode",
        lines=(
            "Bake immediates, flip RW -> RX,",
            "flush icache, bind Table->Jit.",
        ),
    )
    y8 = b7 + 38.0
    desktop.draw_handoff_arrow(
        cx3,
        b7,
        cx0,
        y8,
        pill="Read-execute function pointers",
        dashed=True,
        y_mid=b7 + 17.0,
    )

    desktop.draw_card(
        x=x0 + pad,
        y=y8,
        w=w0 - 2 * pad,
        accent="blue",
        title="8. Direct sub-ns lookups",
        code="PhOnlineJitIndex32Batch()",
        lines=(
            "Call emitted scalar or SIMD",
            "kernel directly on caller thread.",
        ),
    )

    mobile = _render_mobile_stack(
        diagram_id="dev-swimlane-online",
        title="Online JIT handoffs (mobile)",
        desc=(
            "Time-ordered handoffs across Caller, Online Context, Solver Workers, and"
            " RawDog / LLVM JIT."
        ),
        steps=[
            (
                "Caller",
                "blue",
                "1. Create table from memory slice",
                "PhOnlineJitCreateTable32()",
                ("Supply keys, hash function, and", "flags with zero disk I/O."),
                "Keys + flags",
                False,
            ),
            (
                "Online Context -> Solver Workers",
                "teal",
                "2. Solve hypergraph in parallel",
                "GraphEnterSolvingLoop()",
                ("Workers peel 2-graph and return", "the winning Assigned array."),
                "PH_ONLINE_JIT_TABLE *",
                True,
            ),
            (
                "Caller",
                "blue",
                "3. Request specialized JIT compile",
                "PhOnlineJitCompileTable()",
                ("Select RawDog or LLVM backend,", "vector width, and ISA cap."),
                "RAWDOG_EMIT_SPEC",
                False,
            ),
            (
                "RawDog / LLVM JIT",
                "violet",
                "4. Bake immediates & seal RX pages",
                "RawDogFinalizeExecutableCode()",
                ("Embed seeds, shifts, masks, and", "table base; flip RW -> RX."),
                "Table->Jit function pointers",
                True,
            ),
            (
                "Caller",
                "blue",
                "5. Execute direct batch lookups",
                "PhOnlineJitIndex32Batch()",
                ("Invoke compiled scalar or SIMD", "loop (< 1 ns/key in cache)."),
                None,
                False,
            ),
        ],
    )

    return _wrap_quarto_partial(
        diagram_id="dev-swimlane-online",
        desktop_svg=desktop.render(),
        mobile_svg=mobile,
        caption=(
            "The online route omits the file pool completely; RawDog bakes every solved"
            " seed, shift, mask, and table pointer directly into instruction immediates"
            " on the caller's thread."
        ),
    )


def build_dev_swimlane_cuda_partial() -> str:
    desktop = SvgBuilder(
        diagram_id="dev-swimlane-cuda-desktop",
        width=1140,
        height=690,
        title=(
            "Chm02 CUDA GPU solver handoffs across Host Driver, CUDA Device Kernels,"
            " and Output / Device JIT"
        ),
        desc=(
            "Three-column actor swimlane diagram showing GPU solve context setup,"
            " device-side hashing, peeling, ordering, and assignment in"
            " SolveChm02Graph, host materialization and verification, and downstream"
            " file output or CUDA PTX / header lookup."
        ),
    )
    lanes = desktop.draw_swimlane_frame(
        [
            LaneSpec("Host Driver (Chm02)", "Chm02.c / GraphCu.c", "blue", 366.0),
            LaneSpec(
                "CUDA Device Kernels", "src/PerfectHashCuda/Graph.cu", "teal", 368.0
            ),
            LaneSpec(
                "Outputs & Device Lookup",
                "File pool or CUDA JIT / .cuh",
                "violet",
                366.0,
            ),
        ],
        body_bottom=672.0,
    )
    (x0, w0, cx0), (x1, w1, cx1), (x2, w2, cx2) = lanes
    pad = 14.0

    b1 = desktop.draw_card(
        x=x0 + pad,
        y=88.0,
        w=w0 - 2 * pad,
        accent="blue",
        title="1. Upload keys & bind streams",
        code="CreatePerfectHashTableImplChm02",
        lines=(
            "Allocate per-GPU worker solve contexts,",
            "upload key buffer, and draw seed vectors.",
        ),
    )
    y2 = b1 + 42.0
    desktop.draw_handoff_arrow(
        cx0, b1, cx1, y2, pill="Device keys + seeds", y_mid=b1 + 19.0
    )

    b2 = desktop.draw_card(
        x=x1 + pad,
        y=y2,
        w=w1 - 2 * pad,
        accent="teal",
        title="2. GPU hash, peel & assign",
        code="SolveChm02Graph()",
        lines=(
            "Run parallel vertex hash, degree-1 peel,",
            "order stack, assignment, and GPU verify.",
        ),
        badges=(Badge("CUDA", "teal"),),
    )
    y3 = b2 + 42.0
    desktop.draw_handoff_arrow(
        cx1,
        b2,
        cx0,
        y3,
        pill="Winning device arrays (D2H)",
        dashed=True,
        y_mid=b2 + 19.0,
    )

    b3 = desktop.draw_card(
        x=x0 + pad,
        y=y3,
        w=w0 - 2 * pad,
        accent="blue",
        title="3. Materialize & verify on host",
        code="MaterializeChm02Winner -> GraphVerify",
        lines=(
            "Copy winning Assigned table to host RAM",
            "and confirm collision-free bijection.",
        ),
    )
    y4 = b3 + 42.0
    desktop.draw_handoff_arrow(
        cx0, b3, cx2, y4, pill="Verified TABLE_INFO_ON_DISK", y_mid=b3 + 19.0
    )

    desktop.draw_card(
        x=x2 + pad,
        y=y4,
        w=w2 - 2 * pad,
        accent="violet",
        title="4. Emit files or GPU device kernel",
        code="PerfectHashCudaDeviceView.cuh / PTX",
        lines=(
            "Save offline artifacts, or emit PTX / CUDA",
            "C++ source and static_mphf_ref views.",
        ),
    )

    mobile = _render_mobile_stack(
        diagram_id="dev-swimlane-cuda",
        title="Chm02 CUDA handoffs (mobile)",
        desc=(
            "Time-ordered handoffs across Chm02 Host Driver, CUDA Device Kernels, and"
            " Outputs."
        ),
        steps=[
            (
                "Host Driver (Chm02)",
                "blue",
                "1. Upload keys & create GPU contexts",
                "CreatePerfectHashTableImplChm02()",
                ("Bind CUDA streams, device graph", "buffers, and seed draws."),
                "Device keys + seeds",
                False,
            ),
            (
                "CUDA Device Kernels",
                "teal",
                "2. Run GPU hash, peel & assign",
                "SolveChm02Graph()",
                ("Execute hashing, degree peel,", "assignment, and device verify."),
                "D2H winning arrays",
                True,
            ),
            (
                "Host Driver (Chm02)",
                "blue",
                "3. Materialize & verify on host",
                "MaterializeChm02Winner -> GraphVerify",
                ("Copy solved Assigned table to", "host and verify bijection."),
                "Verified table state",
                False,
            ),
            (
                "Outputs & Device Lookup",
                "violet",
                "4. Save files or emit device PTX",
                "PerfectHashCudaDeviceView.cuh",
                ("Feed standard file pool or emit", "CUDA C++ / PTX lookup kernels."),
                None,
                False,
            ),
        ],
    )

    return _wrap_quarto_partial(
        diagram_id="dev-swimlane-cuda",
        desktop_svg=desktop.render(),
        mobile_svg=mobile,
        caption=(
            "Chm02 replaces only the CPU solver pool with device kernels; once"
            " MaterializeChm02Winner() copies the solved table back, host verification,"
            " file output, and JIT emission are unchanged."
        ),
    )


def build_codegen_filework_partial() -> str:
    desktop = SvgBuilder(
        diagram_id="codegen-filework-desktop",
        width=1140,
        height=1094,
        title="Chm01FileWork.c Prepare, Save, and Close memory-mapped pipeline",
        desc=(
            "Three-column swimlane diagram showing VERB_FILE_WORK_TABLE memory-mapped"
            " output lifecycle: EofInits sizing and PrepareFileChm01 header writes"
            " overlapping with Solver Pool, per-file PrepareEvent synchronization"
            " before Save*Chm01 cursor output and UnmapFileChm01, and CloseFileChm01"
            " truncation to NumberOfBytesWritten."
        ),
    )
    lanes = desktop.draw_swimlane_frame(
        [
            LaneSpec(
                "Main Thread (Chm01.c)", "Coordinator & error check", "blue", 360.0
            ),
            LaneSpec("File Work Pool", "Chm01FileWork.c callbacks", "amber", 392.0),
            LaneSpec("Solver Pool", "Graph.c workers", "green", 348.0),
        ],
        body_bottom=1076.0,
    )
    (x0, w0, cx0), (x1, w1, cx1), (x2, w2, cx2) = lanes
    pad = 14.0

    b1 = desktop.draw_card(
        x=x0 + pad,
        y=88.0,
        w=w0 - 2 * pad,
        accent="blue",
        title="1. Submit Prepare & Graph items",
        code="VERB_FILE_WORK_TABLE",
        lines=(
            "Queue FileWorkPrepare for every active",
            "output file before solver threads start.",
        ),
    )

    row2_y = b1 + 64.0
    desktop.draw_handoff_arrow(
        cx0 - 40.0, b1, cx1, row2_y, pill="FILE_WORK_ITEM (Prepare)", y_mid=b1 + 21.0
    )
    desktop.draw_handoff_arrow(
        cx0 + 40.0,
        b1,
        cx2,
        row2_y,
        pill="Submit graphs",
        y_mid=b1 + 43.0,
        pill_cx=cx2 - 125.0,
    )

    b2_file = desktop.draw_card(
        x=x1 + pad,
        y=row2_y,
        w=w1 - 2 * pad,
        accent="amber",
        title="2a. Map EOF & write preambles",
        code="PrepareFileChm01 -> Prepare*Chm01",
        lines=(
            "Size file via EofInits, map BaseAddress,",
            "write headers, signal per-file PrepareEvent.",
        ),
        badges=(Badge("mmap RW", "amber"),),
    )
    b2_solve = desktop.draw_card(
        x=x2 + pad,
        y=row2_y,
        w=w2 - 2 * pad,
        accent="green",
        title="2b. Solve hypergraph",
        code="GraphEnterSolvingLoop()",
        lines=(
            "Search seeds in parallel while",
            "kernel creates & maps files.",
        ),
    )

    row3_y = max(b2_file, b2_solve) + 44.0
    desktop.draw_handoff_arrow(
        cx2,
        b2_solve,
        cx0,
        row3_y,
        pill="SucceededEvent",
        dashed=True,
        y_mid=row3_y - 22.0,
    )

    b3 = desktop.draw_card(
        x=x0 + pad,
        y=row3_y,
        w=w0 - 2 * pad,
        accent="blue",
        title="3. Queue Save & verify graph",
        code="GraphVerify()",
        lines=(
            "Dispatch FileWorkSave per file and check",
            "winning graph concurrently on Main Thread.",
        ),
    )

    row4_y = b3 + 42.0
    desktop.draw_handoff_arrow(
        cx0, b3, cx1, row4_y, pill="FILE_WORK_ITEM (Save)", y_mid=b3 + 20.0
    )

    b4 = desktop.draw_card(
        x=x1 + pad,
        y=row4_y,
        w=w1 - 2 * pad,
        accent="amber",
        title="4. Wait PrepareEvent, emit & unmap",
        code="Save*Chm01 -> RtlPointerToOffset",
        lines=(
            "Wait on file's PrepareEvent, write Output",
            "cursor, store NumberOfBytesWritten, unmap.",
        ),
    )

    row5_y = b4 + 42.0
    desktop.draw_handoff_arrow(
        cx1,
        b4,
        cx0,
        row5_y,
        pill="SaveEvents + NumberOfErrors",
        dashed=True,
        y_mid=b4 + 20.0,
    )

    b5 = desktop.draw_card(
        x=x0 + pad,
        y=row5_y,
        w=w0 - 2 * pad,
        accent="blue",
        title="5. Inspect errors & queue Close",
        code="Item->NumberOfErrors == 0",
        lines=(
            "Check LastResult across all items, then",
            "submit FileWorkClose for every handle.",
        ),
    )

    row6_y = b5 + 42.0
    desktop.draw_handoff_arrow(
        cx0, b5, cx1, row6_y, pill="FILE_WORK_ITEM (Close)", y_mid=b5 + 20.0
    )
    desktop.draw_card(
        x=x1 + pad,
        y=row6_y,
        w=w1 - 2 * pad,
        accent="amber",
        title="6. Truncate to exact cursor offset",
        code="CloseFileChm01()",
        lines=(
            "Truncate file to NumberOfBytesWritten;",
            "if an earlier stage failed, delete file.",
        ),
    )

    mobile = _render_mobile_stack(
        diagram_id="codegen-filework",
        title="Prepare, Save, and Close stages (mobile)",
        desc=(
            "Memory-mapped file lifecycle across Main Thread, File Work Pool, and"
            " Solver Pool."
        ),
        steps=[
            (
                "Main Thread (Chm01.c)",
                "blue",
                "1. Submit Prepare & Graph work",
                "VERB_FILE_WORK_TABLE",
                ("Queue Prepare items for active", "outputs before solver starts."),
                "Prepare + Graph items",
                False,
            ),
            (
                "File Work Pool (overlaps Solver)",
                "amber",
                "2. Map EofInits & write headers",
                "PrepareFileChm01 -> Prepare*Chm01",
                ("Create and map file, write fixed", "preamble, signal PrepareEvent."),
                "Solver signals SucceededEvent",
                True,
            ),
            (
                "Main Thread -> File Work Pool",
                "amber",
                "3. Wait PrepareEvent & emit body",
                "Save*Chm01 -> UnmapFileChm01",
                ("Write through Output cursor and", "record NumberOfBytesWritten."),
                "FILE_WORK_ITEM (Close)",
                False,
            ),
            (
                "File Work Pool",
                "amber",
                "4. Truncate EOF or delete on error",
                "CloseFileChm01()",
                ("Trim file to NumberOfBytesWritten", "or unlink failed output."),
                None,
                False,
            ),
        ],
    )

    return _wrap_quarto_partial(
        diagram_id="codegen-filework",
        desktop_svg=desktop.render(),
        mobile_svg=mobile,
        caption=(
            "Over-provisioned EofInits mappings let Save*Chm01 write through a raw"
            " memory cursor without reallocating; CloseFileChm01 truncates each file to"
            " exact NumberOfBytesWritten."
        ),
    )


def build_cnf_mc_pipeline_partial() -> str:
    desktop = SvgBuilder(
        diagram_id="cnf-mc-pipeline-desktop",
        width=1040,
        height=790,
        title=(
            "From PerfectHashErrors.mc to Windows FormatMessage and POSIX embedded"
            " message tables"
        ),
        desc=(
            "Cross-platform status-code build and runtime pipeline showing"
            " PerfectHashErrors.mc compiled by mc.exe into checked-in"
            " PerfectHashErrors.h and PerfectHashErrors_English.bin, then split into"
            " Windows rc.exe resource embedding vs Linux and macOS ph dev"
            " gen-message-table."
        ),
    )

    b1 = desktop.draw_card(
        x=24.0,
        y=20.0,
        w=992.0,
        accent="blue",
        title="1. Author status codes, severities, and usage banners",
        code="src/PerfectHash/PerfectHashErrors.mc",
        lines=(
            (
                "Single source of truth for all 466 PH_S_*, PH_I_*, and PH_E_*"
                " FACILITY_ITF HRESULT messages."
            ),
        ),
        badges=(Badge("Authoring Source", "blue"),),
    )
    desktop.draw_vertical_arrow(520.0, b1, b1 + 44.0, pill="run-mc.bat / CMake")

    b2 = desktop.draw_card(
        x=24.0,
        y=b1 + 44.0,
        w=992.0,
        accent="amber",
        title="2. Compile message catalog with Windows SDK Message Compiler",
        code="mc.exe  ->  PerfectHashErrors.h + PerfectHashErrors_English.bin + .rc",
        lines=(
            (
                "Emit C symbolic constants, raw Win32 MESSAGE_RESOURCE_DATA binary"
                " table, and resource script."
            ),
        ),
        badges=(Badge("Windows SDK", "amber"),),
    )

    ms_y = b2 + 24.0
    desktop.draw_vertical_arrow(520.0, b2, ms_y - 12.0)
    desktop.draw_milestone(
        34.0,
        1006.0,
        ms_y,
        "Checked into Git so Linux and macOS builds never need mc.exe",
    )

    row3_y = ms_y + 30.0
    desktop.draw_handoff_arrow(520.0, ms_y + 12.0, 265.0, row3_y, y_mid=ms_y + 20.0)
    desktop.draw_handoff_arrow(520.0, ms_y + 12.0, 775.0, row3_y, y_mid=ms_y + 20.0)

    b3_left = desktop.draw_card(
        x=24.0,
        y=row3_y,
        w=482.0,
        accent="green",
        title="3a. Checked-in public C header",
        code="include/PerfectHash/PerfectHashErrors.h",
        lines=("Included directly on Windows, Linux, macOS, and WASM.",),
        badges=(Badge("Committed", "green"),),
    )
    b3_right = desktop.draw_card(
        x=534.0,
        y=row3_y,
        w=482.0,
        accent="green",
        title="3b. Checked-in binary message table",
        code="src/PerfectHash/PerfectHashErrors_English.bin",
        lines=("Portable little-endian Win32 message-table resource blob.",),
        badges=(Badge("Committed", "green"),),
    )

    row4_y = max(b3_left, b3_right) + 46.0
    desktop.draw_handoff_arrow(
        265.0, b3_left, 265.0, row4_y, pill="Windows build (PerfectHashErrors.rc)"
    )
    desktop.draw_handoff_arrow(
        775.0, b3_right, 775.0, row4_y, pill="Linux & macOS CMake build"
    )

    b4_win = desktop.draw_card(
        x=24.0,
        y=row4_y,
        w=482.0,
        accent="blue",
        title="4a. Embed Win32 resource in DLL",
        code="rc.exe  ->  PerfectHash.dll (.rsrc)",
        lines=(
            "Resource compiler links the message table",
            "directly into PerfectHash.dll.",
        ),
        badges=(Badge("Windows", "blue"),),
    )
    b4_posix = desktop.draw_card(
        x=534.0,
        y=row4_y,
        w=482.0,
        accent="violet",
        title="4b. Generate embedded C byte array",
        code="ph dev gen-message-table -> *EnglishBin.c/.h",
        lines=(
            "Convert .bin into PerfectHashErrorsEnglishBin[]",
            "inside the CMake build tree.",
        ),
        badges=(Badge("Linux & macOS", "violet"),),
    )

    row5_y = max(b4_win, b4_posix) + 22.0
    desktop.draw_vertical_arrow(265.0, b4_win, row5_y)
    desktop.draw_vertical_arrow(775.0, b4_posix, row5_y)

    desktop.draw_card(
        x=24.0,
        y=row5_y,
        w=482.0,
        accent="blue",
        title="5a. Win32 FormatMessage() at run time",
        code="PerfectHashPrintError() -> FormatMessageA()",
        lines=("OS formats %1..%n inserts from PerfectHash.dll.",),
    )
    desktop.draw_card(
        x=534.0,
        y=row5_y,
        w=482.0,
        accent="violet",
        title="5b. In-process binary parser at run time",
        code="PerfectHashGetMessageStringFromBin()",
        lines=("Compat layer indexes MESSAGE_RESOURCE_ENTRY directly.",),
    )

    mobile = _render_mobile_stack(
        diagram_id="cnf-mc-pipeline",
        title=".mc message-table build and runtime pipeline (mobile)",
        desc=(
            "How PerfectHashErrors.mc feeds Windows FormatMessage and Linux/macOS"
            " embedded message tables."
        ),
        steps=[
            (
                "Authoring Source",
                "blue",
                "1. Define symbolic HRESULT catalog",
                "src/PerfectHash/PerfectHashErrors.mc",
                ("466 PH_S_*, PH_I_*, and PH_E_*", "codes plus usage banners."),
                "mc.exe (Windows SDK)",
                False,
            ),
            (
                "Committed Git Artifacts",
                "green",
                "2. Check in .h and _English.bin",
                "PerfectHashErrors.h + _English.bin",
                ("Committed to Git so non-Windows", "builds never require mc.exe."),
                None,
                False,
            ),
            (
                "Windows Build & Runtime",
                "blue",
                "3a. rc.exe -> FormatMessageA()",
                "PerfectHash.dll (.rsrc)",
                (
                    "Embed Win32 resource in DLL and",
                    "format messages via FormatMessage.",
                ),
                "or Linux & macOS build",
                True,
            ),
            (
                "Linux & macOS Build & Runtime",
                "violet",
                "3b. gen-message-table -> C array",
                "PerfectHashGetMessageStringFromBin",
                ("Embed PerfectHashErrorsEnglishBin", "and parse blocks in-process."),
                None,
                False,
            ),
        ],
        milestone_after={1: "Split by target OS at build time"},
    )

    return _wrap_quarto_partial(
        diagram_id="cnf-mc-pipeline",
        desktop_svg=desktop.render(),
        mobile_svg=mobile,
        caption=(
            "Committing mc.exe's generated header and binary message table lets Linux"
            " and macOS builds embed identical PH_ERROR() message strings via ph dev"
            " gen-message-table without Windows tools."
        ),
    )


DIAGRAM_BUILDERS = {
    "_dev-phases.qmd": build_dev_phases_partial,
    "_dev-swimlane-offline.qmd": build_dev_swimlane_offline_partial,
    "_dev-swimlane-online.qmd": build_dev_swimlane_online_partial,
    "_dev-swimlane-cuda.qmd": build_dev_swimlane_cuda_partial,
    "_codegen-filework.qmd": build_codegen_filework_partial,
    "_cnf-mc-pipeline.qmd": build_cnf_mc_pipeline_partial,
}

DIAGRAM_LLM_SUMMARIES = {
    "_dev-phases.qmd": (
        "[Diagram: End-to-end phase map : 1. Parse args/options "
        "(`PerfectHashContextTableCreateArgvW` / `PhOnlineJitCreateTable32`) -> "
        "2. Load & project keys (`PerfectHashKeysLoad`) -> "
        "3. Dispatch (`PerfectHashTableCreate`) -> "
        "4a. CPU solve (`GraphEnterSolvingLoop`) or 4b. CUDA GPU solve "
        "(`SolveChm02Graph` -> `MaterializeChm02Winner`) -> "
        "5. Host verify (`GraphVerify`) -> split into "
        "6a. Offline CLI (`FileWorkCallbackChm01` -> project, `.pht1`) and "
        "optional `--JsonOutput` vs "
        "6b. Online JIT (`PhOnlineJitCompileTable` -> `PhOnlineJitIndex32Batch`).]"
    ),
    "_dev-swimlane-offline.qmd": (
        "[Diagram: Offline CLI swimlanes (Main Thread | File Work Pool | Solver"
        " Workers) : Main Thread queues `Prepare` file items before `GRAPH` items so"
        " `PrepareFileChm01` overlaps concurrently with `GraphEnterSolvingLoop`; on"
        " `SucceededEvent`, Main Thread queues `Save` while running `GraphVerify`, then"
        " queues `CloseFileChm01` (truncating to `NumberOfBytesWritten`) and runs"
        " `TestPerfectHashTable` + optional JSONL output.]"
    ),
    "_dev-swimlane-online.qmd": (
        "[Diagram: Online JIT swimlanes (Caller | Online Context | Solver Workers |"
        " RawDog/LLVM JIT) : `PhOnlineJitCreateTable32` solves in parallel with no file"
        " pool and retains `Assigned` in memory; `PhOnlineJitCompileTable` packs"
        " `RAWDOG_EMIT_SPEC` (seeds, shifts, masks, table base), emits and seals `RX`"
        " code pages, and `PhOnlineJitIndex32Batch` invokes the compiled routine"
        " directly.]"
    ),
    "_dev-swimlane-cuda.qmd": (
        "[Diagram: Chm02 CUDA swimlanes (Host Driver | CUDA Device Kernels | Outputs &"
        " Device Lookup) : `CreatePerfectHashTableImplChm02` uploads keys and seeds,"
        " `SolveChm02Graph` runs hashing, peeling, assignment, and device verify on"
        " GPU, `MaterializeChm02Winner` copies the solved table back for `GraphVerify`,"
        " then feeds standard file output or CUDA PTX / `static_mphf_ref`.]"
    ),
    "_codegen-filework.qmd": (
        "[Diagram: Chm01FileWork.c swimlanes (Main Thread | File Work Pool | Solver"
        " Pool) : `PrepareFileChm01` maps `EofInits`-sized files and signals"
        " `PrepareEvent` while Solver Pool runs; `Save*Chm01` waits on `PrepareEvent`,"
        " writes through `Output` cursor, records `NumberOfBytesWritten`, and unmaps;"
        " `CloseFileChm01` truncates EOF or deletes on error.]"
    ),
    "_cnf-mc-pipeline.qmd": (
        "[Diagram: `.mc` message-table pipeline : `PerfectHashErrors.mc` is compiled by"
        " Windows `mc.exe` into committed `PerfectHashErrors.h` and"
        " `PerfectHashErrors_English.bin`; Windows embeds `.rc` into `PerfectHash.dll`"
        " for `FormatMessageA()`, while Linux/macOS run `ph dev gen-message-table`"
        " during CMake build for `PerfectHashGetMessageStringFromBin()`.]"
    ),
}


def render_all_diagrams() -> dict[str, str]:
    """Return deterministic filename -> Quarto partial content for every diagram."""
    return {name: builder() for name, builder in DIAGRAM_BUILDERS.items()}


def sync_diagram_assets(guide_dir: Path | None = None) -> list[Path]:
    """Write all generated diagram partials under docs/guide/assets/diagrams/."""
    target_guide = (
        guide_dir if guide_dir is not None else (resolve_repo_root() / "docs" / "guide")
    )
    out_dir = target_guide / "assets" / "diagrams"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, content in render_all_diagrams().items():
        path = out_dir / name
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written
