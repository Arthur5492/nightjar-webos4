//! Console-grade Visual Controller Studio for Desktop `Controls` and `Controller` settings.
//! Renders a studio-hardware vector controller diagram adapting its silhouette and face-button
//! glyphs (`Xbox`, `PlayStation` DualSense + touchpad, `Nintendo` swapped layout, `Steam Deck`)
//! alongside a live Stick Deadzone & Response Curve graph driven by `Settings::deadzone`.

mod input;

use crate::config::Settings;
use crate::gamepad_types::{DeadZones, Mapping, PadSettings};
use crate::glyphs::Style;
use crate::pads_view::PadEntry;
use crate::pads_view::{PadBrand, PadsView};
use crate::strings::tr;
use crate::theme::{
    ACCENT_TEXT, Look, MOON, ON_MOON, ON_SURFACE, ON_SURFACE_VARIANT, OUTLINE, OUTLINE_VARIANT,
    SURFACE, SURFACE_HIGH, high_contrast, look, radius, regular, semibold, shade, space, text,
};
use crate::ui::settings_previews::Ink;
use crate::ui::{glass, spring};
use egui::{
    Align2, Color32, CornerRadius, Id, Painter, Rect, Sense, Shape, Stroke, StrokeKind, Ui, pos2,
    vec2,
};
use input::{Geometry, Reading};

const CARD_PAD: f32 = 14.0;
const PANEL_H: f32 = 216.0;

/// Pre-translated strings supplied by `controller_section.rs` (scanned by `strings/tests`).
#[derive(Clone, Copy)]
pub(in crate::ui) struct Labels<'a> {
    pub title: &'a str,
    pub scope: &'a str,
    pub stick_response: &'a str,
    pub stick_deadzone: &'a str,
    pub trigger_deadzone: &'a str,
    pub motion: &'a str,
    pub touchpad: &'a str,
    pub vibration: &'a str,
}

/// Controller hardware silhouette and face-button layout shown in the studio diagram.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ui) enum StudioLayout {
    Xbox,
    PlayStation,
    Nintendo,
    SteamDeck,
}

impl StudioLayout {
    pub const ALL: [Self; 4] = [
        Self::Xbox,
        Self::PlayStation,
        Self::Nintendo,
        Self::SteamDeck,
    ];

    /// The layouts the preview offers: no Steam Deck connects to an Apple TV.
    pub fn offered() -> impl Iterator<Item = Self> {
        Self::ALL
            .into_iter()
            .filter(|layout| !(cfg!(target_os = "tvos") && *layout == Self::SteamDeck))
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Xbox => tr("Xbox"),
            Self::PlayStation => tr("PlayStation"),
            Self::Nintendo => tr("Nintendo"),
            Self::SteamDeck => "Steam Deck",
        }
    }

    /// `(south, east, west, north)` button labels for this layout and `swap_face_buttons`.
    pub fn face_labels(self, swapped: bool) -> [&'static str; 4] {
        match (self, swapped) {
            (Self::PlayStation, false) => ["×", "○", "□", "△"],
            (Self::PlayStation, true) => ["○", "×", "△", "□"],
            (Self::Nintendo, _) | (_, true) => ["B", "A", "Y", "X"],
            (Self::Xbox | Self::SteamDeck, false) => ["A", "B", "X", "Y"],
        }
    }

    fn detect(pad: Option<&PadEntry>, style: Style) -> Self {
        if pad.is_some_and(|p| {
            let lower = p.name.to_ascii_lowercase();
            lower.contains("steam") || lower.contains("deck")
        }) {
            return Self::SteamDeck;
        }
        match pad.map(|p| p.brand) {
            Some(PadBrand::PlayStation) => Self::PlayStation,
            Some(PadBrand::Nintendo) => Self::Nintendo,
            Some(PadBrand::Xbox) => Self::Xbox,
            None => match style {
                Style::PlayStation => Self::PlayStation,
                Style::Nintendo => Self::Nintendo,
                Style::Xbox => Self::Xbox,
            },
        }
    }
}

/// Normalized stick response `(0.0..=1.0)` for input deflection `x` (`0.0..=1.0`),
/// inner `deadzone_pct`, and outer saturation `outer_deadzone_pct`.
pub(in crate::ui) fn stick_response(x: f32, deadzone_pct: u32, outer_deadzone_pct: u32) -> f32 {
    let dz = (deadzone_pct as f32 / 100.0).clamp(0.0, 0.95);
    let outer_limit = (1.0 - (outer_deadzone_pct as f32 / 100.0).clamp(0.0, 0.5)).clamp(0.5, 1.0);
    let x = x.clamp(0.0, 1.0);
    if x <= dz {
        0.0
    } else if outer_limit <= dz {
        1.0
    } else {
        ((x - dz) / (outer_limit - dz)).clamp(0.0, 1.0)
    }
}

/// Normalized `(inner, outer)` deadzone ring radii in `0.0..=1.0` on a consistent radial scale so
/// the inner deadzone ring never renders outside the outer saturation ring.
fn stick_ring_fractions(deadzone_pct: u32, outer_deadzone_pct: u32) -> (f32, f32) {
    let outer = (1.0 - (outer_deadzone_pct as f32 / 100.0).clamp(0.0, 0.5)).clamp(0.5, 1.0);
    let inner = (deadzone_pct as f32 / 100.0).clamp(0.0, 0.95).min(outer);
    (inner, outer)
}

/// Sample points `(x, y)` in `0.0..=1.0` for the stick response curve plot, handling the
/// degenerate `outer_limit <= dz` case as a clean vertical step at `dz`.
fn response_curve_points(dz_anim: f32, outer_anim: f32) -> Vec<(f32, f32)> {
    let dz_anim = dz_anim.clamp(0.0, 0.95);
    let outer_anim = outer_anim.clamp(0.0, 0.5);
    let outer_limit = (1.0 - outer_anim).max(dz_anim);
    let dz_pct = (dz_anim * 100.0).round() as u32;
    let outer_pct = (outer_anim * 100.0).round() as u32;
    if outer_limit <= dz_anim + 1e-4 || 100u32.saturating_sub(outer_pct) <= dz_pct {
        vec![(0.0, 0.0), (dz_anim, 0.0), (dz_anim, 1.0), (1.0, 1.0)]
    } else {
        let mid_x = (dz_anim + outer_limit) * 0.5;
        [0.0_f32, dz_anim, mid_x, outer_limit, 1.0]
            .into_iter()
            .map(|x| (x, stick_response(x, dz_pct, outer_pct)))
            .collect()
    }
}

/// Renders the Visual Controller Studio card at the top of `Controls` / `Controller`.
pub(in crate::ui) fn show(
    ui: &mut Ui,
    s: &Settings,
    style: Style,
    pads: &PadsView,
    layered: bool,
    labels: &Labels<'_>,
) {
    let pad = pads.pads.first();
    let default = Mapping::default();
    let map = pad
        .and_then(|p| pads.mappings.get(&p.key))
        .unwrap_or(&default);
    let layout = StudioLayout::detect(pad, style);
    studio(ui, s, pad, map, layout, layered, labels);
}

/// The test page previews unsaved changes for the selected controller, including saved
/// mappings whose device is currently disconnected.
pub(in crate::ui) fn test_pad(ui: &mut Ui, s: &Settings, pad: Option<&PadEntry>, map: &Mapping) {
    let layout = StudioLayout::detect(pad, Style::Xbox);
    studio(
        ui,
        s,
        pad,
        map,
        layout,
        true,
        &super::settings::controller_section::studio_labels(),
    );
}

/// Keep all short presses visible to the test. One continuous hold on the same physical
/// controller exits, even if the selected mapping disabled or reassigned that button.
pub(in crate::ui) fn stop_test(ui: &mut Ui, pads: &PadsView, hold: &mut Option<(u8, f64)>) -> bool {
    use crate::gamepad_types::sdl_button_index::EAST;
    let held = pads.pads.iter().find(|pad| {
        pad.read_raw
            .as_ref()
            .is_some_and(|read| read().0 & (1 << EAST) != 0)
    });
    let now = ui.input(|i| i.time);
    let elapsed = match (held, *hold) {
        (Some(pad), Some((id, since))) if id == pad.index => now - since,
        _ => {
            *hold = held.map(|p| (p.index, now));
            0.0
        }
    };
    if elapsed >= 1.2 {
        *hold = None;
        return true;
    }
    if let Some(pad) = held.or_else(|| pads.pads.first()) {
        let east = Style::of_brands([pad.brand]).face(crate::glyphs::Face::East);
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("{} {}  ·  {}", tr("Hold"), east, tr("Stop test")));
            if held.is_some() {
                ui.add(egui::ProgressBar::new((elapsed / 1.2) as f32).desired_width(80.0));
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(16));
            }
        });
    }
    false
}

fn studio(
    ui: &mut Ui,
    s: &Settings,
    pad: Option<&PadEntry>,
    map: &Mapping,
    default_layout: StudioLayout,
    layered: bool,
    labels: &Labels<'_>,
) {
    let pick_id = pad.map_or_else(
        || Id::unique("controller-studio-layout"),
        |p| ui.scope_id().with(("controller-studio-layout", &p.key)),
    );
    let active_layout = ui.data(|d| d.get_temp(pick_id)).unwrap_or(default_layout);

    let avail = ui.available_width().clamp(200.0, crate::ui::SETTINGS_W);
    let inner_w = (avail - CARD_PAD * 2.0).max(1.0);
    let title_w = ui
        .painter()
        .layout_no_wrap(labels.title.to_owned(), semibold(text::LABEL), *ON_SURFACE)
        .size()
        .x;
    let scope_w = if layered {
        0.0
    } else {
        19.0 + ui
            .painter()
            .layout_no_wrap(
                labels.scope.to_owned(),
                regular(text::CAPTION),
                *ON_SURFACE_VARIANT,
            )
            .size()
            .x
    };
    let pills_w: f32 = StudioLayout::offered()
        .map(|l| {
            ui.painter()
                .layout_no_wrap(l.label().to_owned(), semibold(text::CAPTION), *ON_SURFACE)
                .size()
                .x
                + 16.0
        })
        .sum::<f32>()
        + 6.0 * (StudioLayout::offered().count().saturating_sub(1) as f32);
    let side_by_side = avail >= 560.0;
    let header_stacked = avail < 520.0 || title_w + scope_w + 12.0 + pills_w > inner_w;
    let header_h = if header_stacked { 58.0 } else { 32.0 };
    let body_h = if side_by_side {
        PANEL_H
    } else {
        PANEL_H * 2.0 + space::M
    };
    let card_h = CARD_PAD * 2.0 + header_h + space::S + body_h;
    let (card_rect, _) = ui.allocate_exact_size(vec2(avail, card_h), Sense::hover());

    if ui.is_rect_visible(card_rect) {
        let mut bg = Vec::new();
        glass::group(
            &mut bg,
            ui.ctx(),
            card_rect,
            f32::from(radius::PANEL),
            shade::TINT_GROUP_FILL.get(),
        );
        ui.painter().extend(bg);
    }

    let inner = card_rect.shrink(CARD_PAD);
    paint_header(
        ui,
        inner,
        header_stacked,
        layered,
        active_layout,
        pick_id,
        labels,
    );

    let body_top = inner.top() + header_h + space::S;
    let (pad_rect, curve_rect) = if side_by_side {
        let gap = space::M;
        let pad_w = ((inner.width() - gap) * 0.58).round();
        let curve_w = (inner.width() - gap - pad_w).max(120.0);
        (
            Rect::from_min_size(pos2(inner.left(), body_top), vec2(pad_w, PANEL_H)),
            Rect::from_min_size(
                pos2(inner.left() + pad_w + gap, body_top),
                vec2(curve_w, PANEL_H),
            ),
        )
    } else {
        (
            Rect::from_min_size(pos2(inner.left(), body_top), vec2(inner.width(), PANEL_H)),
            Rect::from_min_size(
                pos2(inner.left(), body_top + PANEL_H + space::M),
                vec2(inner.width(), PANEL_H),
            ),
        )
    };

    if ui.is_rect_visible(card_rect) {
        let geom = Geometry::new(pad_rect, active_layout);
        let reading = geom.read(ui, pad, map, PadSettings::from(s));
        paint_controller_panel(ui, pad_rect, s, active_layout, labels, &geom, &reading);
        paint_curve_panel(ui, curve_rect, &reading, labels);
    }
}

fn paint_header(
    ui: &mut Ui,
    inner: Rect,
    stacked: bool,
    layered: bool,
    active: StudioLayout,
    pick_id: Id,
    labels: &Labels<'_>,
) {
    let painter = ui.painter();
    let title = painter.layout_no_wrap(labels.title.to_owned(), semibold(text::LABEL), *ON_SURFACE);
    let title_pos = pos2(inner.left(), inner.top() + 4.0);
    painter.galley(title_pos, title.clone(), *ON_SURFACE);

    let pill_y = if stacked {
        inner.top() + 26.0
    } else {
        inner.top() + 1.0
    };
    let pills: Vec<_> = StudioLayout::offered()
        .map(|layout| {
            let words = layout.label();
            let g =
                ui.painter()
                    .layout_no_wrap(words.to_owned(), semibold(text::CAPTION), *ON_SURFACE);
            let w = g.size().x + 16.0;
            (layout, words, g, w)
        })
        .collect();
    let total_w: f32 = pills.iter().map(|(_, _, _, w)| *w).sum::<f32>()
        + 6.0 * (pills.len().saturating_sub(1) as f32);
    let pills_left = if stacked {
        inner.left()
    } else {
        (inner.right() - total_w).max(inner.left())
    };

    if !layered {
        let scope = ui.painter().layout_no_wrap(
            labels.scope.to_owned(),
            regular(text::CAPTION),
            *ON_SURFACE_VARIANT,
        );
        let sx = title_pos.x + title.size().x + 10.0;
        let limit_x = if stacked {
            inner.right()
        } else {
            pills_left - 8.0
        };
        if sx + 9.0 + scope.size().x <= limit_x {
            ui.painter().circle_filled(
                pos2(sx + 3.0, title_pos.y + title.size().y / 2.0),
                2.5,
                *ACCENT_TEXT,
            );
            ui.painter().galley(
                pos2(
                    sx + 9.0,
                    title_pos.y + (title.size().y - scope.size().y) / 2.0,
                ),
                scope,
                *ON_SURFACE_VARIANT,
            );
        }
    }

    let mut x = pills_left;

    for (layout, words, g, w) in pills {
        let rect = Rect::from_min_size(pos2(x, pill_y), vec2(w, 30.0));
        x += w + 6.0;
        if rect.left() < inner.left() - 1.0 || rect.right() > inner.right() + 1.0 {
            continue;
        }
        let selected = layout == active;
        let resp = ui.interact(rect, pick_id.with(layout as u8), Sense::click());
        resp.widget_info(move || {
            egui::WidgetInfo::selected(egui::Role::Button, true, selected, words)
        });
        if resp.clicked() {
            ui.data_mut(|d| d.insert_temp(pick_id, layout));
        }
        let round = CornerRadius::same(15);
        let (fill, stroke, ink) = if selected {
            let f = if high_contrast() {
                Color32::TRANSPARENT
            } else {
                MOON.gamma_multiply(0.18)
            };
            (f, Stroke::new(1.3, *ACCENT_TEXT), *ACCENT_TEXT)
        } else {
            let f = if resp.hovered() || resp.has_focus() {
                *SURFACE_HIGH
            } else {
                *SURFACE
            };
            (f, Stroke::new(1.0, *OUTLINE_VARIANT), *ON_SURFACE_VARIANT)
        };
        ui.painter()
            .rect(rect, round, fill, stroke, StrokeKind::Inside);
        ui.painter().galley(
            pos2(
                rect.center().x - g.size().x / 2.0,
                rect.center().y - g.size().y / 2.0,
            ),
            g,
            ink,
        );
        crate::ui::focus_ring(ui, rect, &resp, 12);
    }
}

fn panel_box(painter: &Painter, rect: Rect) {
    let fill = match look() {
        Look::Day => *SURFACE,
        Look::Night => Color32::from_rgb(0x11, 0x13, 0x19),
        Look::Oled | Look::HighContrast => Color32::BLACK,
    };
    painter.rect(
        rect,
        CornerRadius::same(radius::CONTROL),
        fill,
        Stroke::new(1.0, *OUTLINE_VARIANT),
        StrokeKind::Inside,
    );
}

fn paint_controller_panel(
    ui: &mut Ui,
    rect: Rect,
    s: &Settings,
    layout: StudioLayout,
    labels: &Labels<'_>,
    geom: &Geometry,
    reading: &Reading,
) {
    let painter = ui.painter();
    panel_box(painter, rect);
    let c = geom.center;
    let u = geom.unit;
    let p = |dx: f32, dy: f32| c + vec2(dx * u, dy * u);

    let body_fill = match look() {
        Look::Day => *SURFACE_HIGH,
        Look::Night => Color32::from_rgb(0x18, 0x1B, 0x24),
        Look::Oled => Color32::from_rgb(0x10, 0x12, 0x18),
        Look::HighContrast => Color32::BLACK,
    };
    let rim = Stroke::new(1.5, *OUTLINE);
    let quiet_rim = Stroke::new(1.1, *OUTLINE_VARIANT);
    for (i, travel) in [reading.report.lt, reading.report.rt]
        .into_iter()
        .enumerate()
    {
        let trig = geom.triggers[i];
        painter.rect(
            trig,
            CornerRadius::same(4),
            body_fill,
            quiet_rim,
            StrokeKind::Inside,
        );
        let mut bar = trig.shrink(1.5);
        let fill_w = bar.width() * f32::from(travel) / 255.0;
        if i == 0 {
            bar.min.x = bar.right() - fill_w;
        } else {
            bar.max.x = bar.left() + fill_w;
        }
        if travel > 0 {
            painter.rect_filled(bar, CornerRadius::same(2), *ACCENT_TEXT);
        }
        let bump = geom.shoulders[i];
        painter.rect(
            bump,
            CornerRadius::same(3),
            if reading.down(9 + i) {
                *ACCENT_TEXT
            } else {
                body_fill
            },
            rim,
            StrokeKind::Inside,
        );
        let value = format!("{}%", (f32::from(travel) * 100.0 / 255.0).round());
        painter.text(
            if i == 0 {
                trig.left_center() - vec2(5.0, 0.0)
            } else {
                trig.right_center() + vec2(5.0, 0.0)
            },
            if i == 0 {
                Align2::RIGHT_CENTER
            } else {
                Align2::LEFT_CENTER
            },
            value,
            regular(text::CAPTION),
            if travel > 0 {
                *ACCENT_TEXT
            } else {
                *ON_SURFACE_VARIANT
            },
        );
    }

    if layout == StudioLayout::SteamDeck {
        let deck = Rect::from_center_size(p(0.0, 2.0), vec2(204.0 * u, 84.0 * u));
        painter.rect(
            deck,
            CornerRadius::same((18.0 * u) as u8),
            body_fill,
            rim,
            StrokeKind::Inside,
        );
        let screen = Rect::from_center_size(p(0.0, 2.0), vec2(90.0 * u, 56.0 * u));
        painter.rect(
            screen,
            CornerRadius::same(4),
            shade::TINT_TRACK_FILL.get(),
            Stroke::new(1.2, *ACCENT_TEXT),
            StrokeKind::Inside,
        );
        for side in [-1.0_f32, 1.0] {
            let pad = Rect::from_center_size(p(side * 64.0, 18.0), vec2(20.0 * u, 20.0 * u));
            painter.rect(
                pad,
                CornerRadius::same(3),
                *SURFACE,
                Stroke::new(1.1, *ACCENT_TEXT),
                StrokeKind::Inside,
            );
        }
    } else {
        // Two convex grips and the bridge share one continuous outline. Round the
        // bends in the shoulder and the heel while keeping the stick wells clear.
        painter.rect_filled(
            Rect::from_min_max(p(-42.0, -32.0), p(42.0, 22.0)),
            0,
            body_fill,
        );
        let mut outline = Vec::with_capacity(60);
        for side in [1.0, -1.0] {
            let at = |x: f32, y| p(x * side, y);
            let mut handle = Vec::with_capacity(30);
            handle.extend([at(42.0, -32.0), at(58.0, -32.0)]);
            for (bend, end) in [
                (at(81.0, -32.0), at(88.0, -5.0)),
                (at(99.0, 33.0), at(90.0, 42.0)),
                (at(78.0, 54.0), at(64.0, 42.0)),
                (at(53.0, 32.0), at(42.0, 22.0)),
            ] {
                let start = *handle.last().unwrap();
                for j in 1..=7 {
                    let t = j as f32 / 7.0;
                    handle.push(start.lerp(bend, t).lerp(bend.lerp(end, t), t));
                }
            }
            if side < 0.0 {
                handle.reverse();
            }
            outline.extend_from_slice(&handle);
            painter.add(Shape::convex_polygon(handle, body_fill, Stroke::NONE));
        }
        painter.add(Shape::closed_line(outline, rim));
    }

    if layout == StudioLayout::PlayStation {
        let tp = Rect::from_center_size(p(0.0, -15.0), vec2(54.0 * u, 24.0 * u));
        let tp_stroke = if s.gamepad_touchpad_as_mouse {
            Stroke::new(1.6, *ACCENT_TEXT)
        } else {
            quiet_rim
        };
        let tp_fill = if s.gamepad_touchpad_as_mouse && !high_contrast() {
            MOON.gamma_multiply(0.16)
        } else {
            *SURFACE
        };
        painter.rect(
            tp,
            CornerRadius::same(4),
            tp_fill,
            tp_stroke,
            StrokeKind::Inside,
        );
    }
    for (i, center) in geom.menu.into_iter().enumerate() {
        let pressed = reading.down(4 + i);
        let stroke = if i == 1 || pressed {
            *ACCENT_TEXT
        } else {
            *OUTLINE
        };
        painter.circle(
            center,
            if i == 1 { 5.4 * u } else { 3.3 * u },
            if pressed { *MOON } else { *SURFACE },
            Stroke::new(1.3, stroke),
        );
    }

    let dpad = geom.dpad;
    let stick_r = 12.5 * u;
    let DeadZones {
        stick, stick_outer, ..
    } = reading.zones;
    let (dz_frac, outer_frac) = stick_ring_fractions(stick.into(), stick_outer.into());
    for (index, axes) in [reading.report.ls, reading.report.rs]
        .into_iter()
        .enumerate()
    {
        let center = geom.sticks[index];
        painter.circle(center, stick_r, *SURFACE, quiet_rim);
        if dz_frac > 0.0 {
            if !high_contrast() {
                painter.circle_filled(center, stick_r * dz_frac, MOON.gamma_multiply(0.22));
            }
            painter.circle_stroke(center, stick_r * dz_frac, Stroke::new(1.5, *ACCENT_TEXT));
        }
        if stick_outer > 0 {
            painter.circle_stroke(center, stick_r * outer_frac, Stroke::new(1.1, *ACCENT_TEXT));
        }
        let offset = vec2(f32::from(axes.0), -f32::from(axes.1)) / 32767.0;
        let puck = center + offset / offset.length().max(1.0) * (stick_r - 3.0 * u);
        let lit = offset.length_sq() > 0.0001 || reading.down(7 + index);
        painter.circle_filled(
            puck,
            3.5 * u,
            if lit {
                *ACCENT_TEXT
            } else {
                *ON_SURFACE_VARIANT
            },
        );
        if reading.down(7 + index) {
            painter.circle_stroke(center, stick_r, Stroke::new(2.0, *ACCENT_TEXT));
        }
    }

    let (arm, thick) = (7.5 * u, 4.6 * u);
    painter.rect_filled(
        Rect::from_center_size(dpad, vec2(arm * 2.0, thick)),
        CornerRadius::same(2),
        *OUTLINE,
    );
    painter.rect_filled(
        Rect::from_center_size(dpad, vec2(thick, arm * 2.0)),
        CornerRadius::same(2),
        *OUTLINE,
    );

    for (index, dir) in [-egui::Vec2::Y, egui::Vec2::Y, -egui::Vec2::X, egui::Vec2::X]
        .into_iter()
        .enumerate()
    {
        if reading.down(index + 11) {
            painter.circle_filled(dpad + dir * (arm * 0.75), thick * 0.72, *ACCENT_TEXT);
        }
    }

    let btn_r = if layout == StudioLayout::SteamDeck {
        4.8 * u
    } else {
        6.2 * u
    };
    // The thin ring follows the physical press. The solid button is the mapped output.
    for (idx, glyph) in layout.face_labels(false).into_iter().enumerate() {
        let bc = geom.face[idx];
        let accent = reading.down(idx);
        if reading.raw_buttons & (1 << idx) != 0 {
            painter.circle_stroke(bc, btn_r + 2.0, Stroke::new(1.0, *ON_SURFACE));
        }
        let fill = if accent { *MOON } else { *SURFACE };
        let stroke = if accent {
            Stroke::new(1.4, *ACCENT_TEXT)
        } else {
            Stroke::new(1.1, *OUTLINE)
        };
        painter.circle(bc, btn_r, fill, stroke);
        let ink = if accent { *ON_MOON } else { *ON_SURFACE };
        painter.text(
            bc,
            Align2::CENTER_CENTER,
            glyph,
            semibold((9.5 * u).clamp(8.0, 11.5)),
            ink,
        );
    }

    let pills = [
        (labels.motion, s.controller_motion),
        (
            labels.touchpad,
            s.gamepad_touchpad_as_mouse || layout == StudioLayout::PlayStation,
        ),
        (labels.vibration, !s.disable_rumble),
    ];
    let avail_pills = (rect.width() - 20.0 - 16.0).max(60.0);
    let natural: Vec<f32> = pills
        .iter()
        .map(|(word, _)| {
            painter
                .layout_no_wrap((*word).to_owned(), regular(text::CAPTION), *ON_SURFACE)
                .size()
                .x
                + 16.0
        })
        .collect();
    let natural_sum: f32 = natural.iter().sum();
    let per_pill_max = if natural_sum <= avail_pills {
        avail_pills
    } else {
        (avail_pills / pills.len() as f32).max(40.0)
    };
    let mut x = rect.left() + 10.0;
    let foot_y = rect.bottom() - 21.0;
    for (word, active) in pills {
        let mut job = egui::text::LayoutJob::simple_singleline(
            word.to_owned(),
            regular(text::CAPTION),
            *ON_SURFACE,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width((per_pill_max - 14.0).max(20.0));
        let g = painter.layout_job(job);
        let w = (g.size().x + 16.0).min(rect.right() - 8.0 - x);
        if w < 24.0 {
            break;
        }
        let pill = Rect::from_min_size(pos2(x, foot_y), vec2(w, 16.0));
        painter.circle_filled(
            pos2(pill.left() + 6.0, pill.center().y),
            2.6,
            if active {
                *ACCENT_TEXT
            } else {
                *OUTLINE_VARIANT
            },
        );
        let ink = if active {
            *ON_SURFACE
        } else {
            *ON_SURFACE_VARIANT
        };
        painter.galley(
            pos2(pill.left() + 12.0, pill.center().y - g.size().y / 2.0),
            g,
            ink,
        );
        x += w + 8.0;
    }
}

fn paint_curve_panel(ui: &mut Ui, rect: Rect, reading: &Reading, labels: &Labels<'_>) {
    let DeadZones {
        stick,
        stick_outer,
        trigger,
    } = reading.zones;
    let painter = ui.painter();
    panel_box(painter, rect);

    let inner = rect.shrink(10.0);
    let heading = painter.layout_no_wrap(
        labels.stick_response.to_owned(),
        semibold(text::CAPTION),
        *ON_SURFACE,
    );
    let (raw, output) = reading.stick;
    let readout = format!("{:.0}% → {:.0}%", raw * 100.0, output * 100.0);
    let numbers = painter.layout_no_wrap(readout, semibold(text::CAPTION), *ACCENT_TEXT);
    let below = heading.size().x + numbers.size().x + 8.0 > inner.width();
    let head_h = heading.size().y + if below { numbers.size().y } else { 0.0 };
    painter.galley(
        pos2(
            inner.right() - numbers.size().x,
            inner.top() + head_h - numbers.size().y,
        ),
        numbers,
        *ACCENT_TEXT,
    );
    painter.galley(inner.min, heading, *ON_SURFACE);

    let dz_anim = spring::animate(
        ui.ctx(),
        Id::unique("studio-dz"),
        (stick as f32 / 100.0).clamp(0.0, 0.95),
        spring::FOCUS,
    )
    .clamp(0.0, 0.95);
    let outer_anim = spring::animate(
        ui.ctx(),
        Id::unique("studio-outer-dz"),
        (stick_outer as f32 / 100.0).clamp(0.0, 0.5),
        spring::FOCUS,
    )
    .clamp(0.0, 0.5);

    let foot_str = if stick_outer > 0 {
        format!(
            "{}: {}% / {}%  ·  {}: {}%",
            labels.stick_deadzone, stick, stick_outer, labels.trigger_deadzone, trigger
        )
    } else {
        format!(
            "{}: {}%  ·  {}: {}%",
            labels.stick_deadzone, stick, labels.trigger_deadzone, trigger
        )
    };
    let mut foot_job = egui::text::LayoutJob::simple_singleline(
        foot_str,
        regular(text::CAPTION),
        *ON_SURFACE_VARIANT,
    );
    foot_job.wrap = egui::text::TextWrapping::truncate_at_width(inner.width().max(40.0));
    let foot = painter.layout_job(foot_job);
    let foot_h = foot.size().y;
    painter.galley(
        pos2(inner.left(), inner.bottom() - foot_h),
        foot,
        *ON_SURFACE_VARIANT,
    );

    let plot = Rect::from_min_max(
        pos2(inner.left() + 2.0, inner.top() + head_h + 6.0),
        pos2(inner.right() - 2.0, inner.bottom() - foot_h - 6.0),
    );
    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }

    let ink = Ink::now();
    for step in 0..=4 {
        let t = step as f32 / 4.0;
        let gx = egui::lerp(plot.left()..=plot.right(), t);
        let gy = egui::lerp(plot.top()..=plot.bottom(), t);
        painter.line_segment(
            [pos2(gx, plot.top()), pos2(gx, plot.bottom())],
            Stroke::new(1.0, ink.quiet),
        );
        painter.line_segment(
            [pos2(plot.left(), gy), pos2(plot.right(), gy)],
            Stroke::new(1.0, ink.quiet),
        );
    }

    painter.extend(Shape::dashed_line(
        &[plot.left_bottom(), plot.right_top()],
        Stroke::new(1.1, ink.reference.gamma_multiply(0.55)),
        4.0,
        3.0,
    ));

    let knee_x = egui::lerp(plot.left()..=plot.right(), dz_anim);
    let outer_limit = (1.0 - outer_anim).max(dz_anim);
    let outer_x = egui::lerp(plot.left()..=plot.right(), outer_limit);
    if dz_anim > 0.005 && !ink.high {
        painter.rect_filled(
            Rect::from_min_max(pos2(plot.left(), plot.top()), pos2(knee_x, plot.bottom())),
            CornerRadius::ZERO,
            MOON.gamma_multiply(0.10),
        );
    }
    if outer_anim > 0.005 && !ink.high {
        painter.rect_filled(
            Rect::from_min_max(pos2(outer_x, plot.top()), pos2(plot.right(), plot.bottom())),
            CornerRadius::ZERO,
            MOON.gamma_multiply(0.10),
        );
    }
    if dz_anim > 0.005 {
        painter.extend(Shape::dashed_line(
            &[pos2(knee_x, plot.top()), pos2(knee_x, plot.bottom())],
            Stroke::new(1.1, *ACCENT_TEXT),
            3.0,
            3.0,
        ));
    }
    if outer_anim > 0.005 {
        painter.extend(Shape::dashed_line(
            &[pos2(outer_x, plot.top()), pos2(outer_x, plot.bottom())],
            Stroke::new(1.1, *ACCENT_TEXT),
            3.0,
            3.0,
        ));
    }
    if !ink.high {
        painter.add(Shape::convex_polygon(
            vec![
                pos2(knee_x, plot.bottom()),
                pos2(outer_x, plot.top()),
                plot.right_top(),
                plot.right_bottom(),
            ],
            ink.wash,
            Stroke::NONE,
        ));
    }
    let pts: Vec<_> = response_curve_points(dz_anim, outer_anim)
        .into_iter()
        .map(|(x, y)| {
            pos2(
                egui::lerp(plot.left()..=plot.right(), x),
                egui::lerp(plot.bottom()..=plot.top(), y),
            )
        })
        .collect();
    painter.add(Shape::line(pts, Stroke::new(2.4, ink.get)));
    painter.circle_filled(pos2(knee_x, plot.bottom()), 3.2, ink.get);
    if outer_anim > 0.005 {
        painter.circle_filled(pos2(outer_x, plot.top()), 3.2, ink.get);
    }
    if raw > 0.0 {
        let marker = pos2(
            plot.left() + plot.width() * raw,
            plot.bottom() - plot.height() * output,
        );
        painter.line_segment(
            [pos2(marker.x, plot.bottom()), marker],
            Stroke::new(1.0, *ACCENT_TEXT),
        );
        painter.circle(marker, 5.0, *MOON, Stroke::new(1.8, *ON_SURFACE));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_adapt_face_labels_and_nintendo_swap() {
        assert_eq!(StudioLayout::Xbox.face_labels(false), ["A", "B", "X", "Y"]);
        assert_eq!(StudioLayout::Xbox.face_labels(true), ["B", "A", "Y", "X"]);
        assert_eq!(
            StudioLayout::PlayStation.face_labels(false),
            ["×", "○", "□", "△"]
        );
        assert_eq!(
            StudioLayout::Nintendo.face_labels(false),
            ["B", "A", "Y", "X"]
        );
        assert_eq!(
            StudioLayout::SteamDeck.face_labels(false),
            ["A", "B", "X", "Y"]
        );
    }

    #[test]
    fn stick_response_holds_zero_in_deadzone_and_ramps_to_one() {
        assert_eq!(stick_response(0.0, 15, 0), 0.0);
        assert_eq!(stick_response(0.15, 15, 0), 0.0);
        assert!((stick_response(0.575, 15, 0) - 0.5).abs() < 1e-4);
        assert!((stick_response(1.0, 15, 0) - 1.0).abs() < 1e-4);
        // Inner 10% + outer 20%: [0.10, 0.80] -> [0.0, 1.0], saturating at 0.80.
        assert_eq!(stick_response(0.10, 10, 20), 0.0);
        assert!((stick_response(0.45, 10, 20) - 0.5).abs() < 1e-4);
        assert!((stick_response(0.80, 10, 20) - 1.0).abs() < 1e-4);
        assert!((stick_response(1.0, 10, 20) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn deadzone_rings_share_scale_and_degenerate_curve_steps_cleanly() {
        // Consistent [0..=1] radial scaling: inner never renders outside outer.
        for dz in [0, 10, 35, 50, 70, 95] {
            for outer in [0, 15, 35, 50] {
                let (inner_r, outer_r) = stick_ring_fractions(dz, outer);
                assert!(
                    inner_r <= outer_r,
                    "inner ring {inner_r} exceeded outer ring {outer_r} for dz={dz}%, outer={outer}%"
                );
            }
        }
        assert_eq!(stick_ring_fractions(35, 35), (0.35, 0.65));
        assert_eq!(stick_ring_fractions(70, 50), (0.50, 0.50));

        // Degenerate `outer_limit <= dz`: vertical step from (dz, 0) to (dz, 1), not a ramp to (1, 1).
        assert_eq!(
            response_curve_points(0.60, 0.50),
            vec![(0.0, 0.0), (0.60, 0.0), (0.60, 1.0), (1.0, 1.0)]
        );
        assert_eq!(
            response_curve_points(0.50, 0.50),
            vec![(0.0, 0.0), (0.50, 0.0), (0.50, 1.0), (1.0, 1.0)]
        );
        // Normal curve ramps linearly from dz to 1 - outer.
        let normal = response_curve_points(0.10, 0.20);
        assert_eq!(normal.len(), 5);
        assert_eq!(normal[1], (0.10, 0.0));
        assert!((normal[2].0 - 0.45).abs() < 1e-5 && (normal[2].1 - 0.5).abs() < 1e-5);
        assert!((normal[3].0 - 0.80).abs() < 1e-5 && (normal[3].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn layout_pills_tab_left_to_right_in_wide_and_stacked_headers() {
        crate::theme::own_palette();
        let labels = Labels {
            title: "Controller Studio",
            scope: "Applies to every game",
            stick_response: "Stick response",
            stick_deadzone: "Stick dead zone",
            trigger_deadzone: "Trigger dead zone",
            motion: "Motion controls",
            touchpad: "Touchpad input",
            vibration: "Vibration",
        };
        let settings = Settings::default();
        let pads = PadsView::default();
        for width in [680.0_f32, 420.0_f32] {
            let ctx = egui::Context::default();
            let pick_id = Id::unique("controller-studio-layout");
            let ids: Vec<Id> = StudioLayout::ALL
                .into_iter()
                .map(|l| pick_id.with(l as u8))
                .collect();
            let run_frame = |events: Vec<egui::Event>| {
                let mut raw = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(width, 600.0))),
                    events,
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw.take(), |ui| {
                    show(ui, &settings, Style::Xbox, &pads, false, &labels);
                });
                out.textures_delta.clear();
            };
            run_frame(Vec::new());
            ctx.memory_mut(|m| m.request_focus(ids[0]));
            run_frame(Vec::new());
            assert_eq!(
                ctx.memory(|m| m.focused()),
                Some(ids[0]),
                "width={width}: starts on Xbox"
            );
            for expected in &ids[1..] {
                run_frame(vec![egui::Event::Key {
                    key: egui::Key::Tab,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }]);
                assert_eq!(
                    ctx.memory(|m| m.focused()),
                    Some(*expected),
                    "width={width}: Tab advances left-to-right"
                );
            }
        }
    }

    #[test]
    fn stop_test_requests_repaints_while_east_held_and_exits_after_hold_duration() {
        use std::sync::{
            Arc,
            atomic::{AtomicU32, Ordering},
        };
        use std::time::Duration;

        crate::theme::own_palette();
        let ctx = egui::Context::default();
        let buttons = Arc::new(AtomicU32::new(0));
        let input = Arc::clone(&buttons);
        let pads = PadsView {
            pads: vec![PadEntry {
                index: 0,
                key: "pad".into(),
                name: "Pad".into(),
                brand: crate::pads_view::PadBrand::Xbox,
                read_raw: Some(Arc::new(move || (input.load(Ordering::Relaxed), [0; 6]))),
            }],
            ..PadsView::default()
        };
        let mut hold = None;
        let mut t = 1.0_f64;
        let mut step = |time: f64| {
            let mut exited = false;
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 200.0))),
                time: Some(time),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw, |ui| {
                exited = stop_test(ui, &pads, &mut hold);
            });
            out.textures_delta.clear();
            let delay = out.viewport_output[&egui::ViewportId::ROOT].repaint_delay;
            (exited, delay)
        };

        // Settle initial egui font/layout frames with East released.
        let mut idle_delay = Duration::ZERO;
        for _ in 0..8 {
            let (exited, delay) = step(t);
            assert!(!exited);
            idle_delay = delay;
            t += 0.05;
        }
        assert!(
            idle_delay > Duration::from_secs(1),
            "released stop_test should stay idle: {idle_delay:?}"
        );

        // Hold East steadily with no new input events; drive frames strictly by `repaint_delay`.
        buttons.store(
            1 << crate::gamepad_types::sdl_button_index::EAST,
            Ordering::Relaxed,
        );
        let mut exited = false;
        let mut frames = 0;
        for _ in 0..100 {
            frames += 1;
            let (done, delay) = step(t);
            if done {
                exited = true;
                break;
            }
            assert!(
                delay <= Duration::from_millis(20),
                "stop_test must schedule timely repaints while East is held (frame {frames}): {delay:?}"
            );
            t += delay.max(Duration::from_millis(1)).as_secs_f64();
        }
        assert!(
            exited,
            "holding East must exit controller test within 1.2s without extra events"
        );
        assert!(hold.is_none());
    }
}
