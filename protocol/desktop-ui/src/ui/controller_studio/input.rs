//! Hit targets and live readings for Controller Studio. Pointer samples stay local to the
//! preview and follow the same per-controller remaps, swaps and dead zones as SDL samples.

use super::StudioLayout;
use crate::gamepad_types::{
    AXIS_NAMES, BUTTON_MAP, BUTTON_NAMES, DeadZones, Mapping, PadSettings, Report,
};
use crate::pads_view::PadEntry;
use crate::strings::tr;
use egui::{CursorIcon, Pos2, Rect, Sense, Ui, Vec2, vec2};

type Raw = (u32, [i16; 6]);

pub(super) struct Reading {
    pub report: Report,
    pub zones: DeadZones,
    pub stick: (f32, f32),
    pub raw_buttons: u32,
}

impl Reading {
    pub fn down(&self, index: usize) -> bool {
        self.report.buttons & BUTTON_MAP[index] != 0
    }

    pub fn sample(raw: Raw, map: &Mapping, settings: PadSettings) -> Self {
        let report = map.apply(raw.0, raw.1, settings);
        // Plot the stick with the most travel. Measure after routing axes but before the
        // response curve, so a swapped, inverted or disabled axis cannot move the wrong dot.
        let axis = |source: i8| match source.unsigned_abs() {
            0 => 0.0,
            n => f32::from(raw.1[usize::from(n) - 1]) / 32767.0,
        };
        let magnitude = |i: usize, out: (i16, i16)| {
            let input = axis(map.axes[i]).hypot(axis(map.axes[i + 1]));
            let output = f32::from(out.0).hypot(f32::from(out.1)) / 32767.0;
            (input.min(1.0), output.min(1.0))
        };
        let l = magnitude(0, report.ls);
        let r = magnitude(2, report.rs);
        Self {
            report,
            zones: map.dead_zones(settings.dead_zones),
            stick: if r.0 > l.0 { r } else { l },
            raw_buttons: raw.0,
        }
    }
}

pub(super) struct Geometry {
    pub center: Pos2,
    pub unit: f32,
    pub sticks: [Pos2; 2],
    pub triggers: [Rect; 2],
    pub shoulders: [Rect; 2],
    pub menu: [Pos2; 3],
    pub dpad: Pos2,
    pub face: [Pos2; 4],
}

impl Geometry {
    pub fn new(panel: Rect, layout: StudioLayout) -> Self {
        let mut stage = panel;
        stage.max.y -= 26.0;
        let c = stage.center() + vec2(0.0, 4.0);
        let u = (stage.width() / 232.0)
            .min(stage.height() / 128.0)
            .clamp(0.55, 1.5);
        let p = |x, y| c + vec2(x, y) * u;
        let (ls, dpad, rs) = match layout {
            StudioLayout::PlayStation => (p(-28.0, 10.0), p(-56.0, -10.0), p(28.0, 10.0)),
            StudioLayout::SteamDeck => (p(-62.0, -14.0), p(-87.0, -4.0), p(62.0, -14.0)),
            StudioLayout::Xbox | StudioLayout::Nintendo => {
                (p(-54.0, -10.0), p(-30.0, 8.0), p(30.0, 8.0))
            }
        };
        let deck = layout == StudioLayout::SteamDeck;
        let cluster = if deck { p(86.0, -6.0) } else { p(56.0, -10.0) };
        let step = if deck { 8.5 } else { 11.5 };
        let y = if deck { -46.0 } else { -37.0 };
        Self {
            center: c,
            unit: u,
            sticks: [ls, rs],
            menu: [-1.0, 0.0, 1.0].map(|side| {
                p(
                    16.0 * side,
                    match layout {
                        StudioLayout::PlayStation => 6.0,
                        StudioLayout::SteamDeck => 0.0,
                        _ => -12.0,
                    },
                )
            }),
            dpad,
            face: [Vec2::Y, Vec2::X, -Vec2::X, -Vec2::Y].map(|dir| cluster + dir * (step * u)),
            triggers: [-1.0, 1.0]
                .map(|side| Rect::from_center_size(p(side * 60.0, y - 12.0), vec2(32.0, 11.0) * u)),
            shoulders: [-1.0, 1.0]
                .map(|side| Rect::from_center_size(p(side * 58.0, y), vec2(38.0, 8.0) * u)),
        }
    }

    fn stick(&self, index: usize, pos: Pos2) -> Raw {
        let delta = (pos - self.sticks[index]) / (12.5 * self.unit);
        let travel = delta / delta.length().max(1.0) * 32767.0;
        let mut axes = [0; 6];
        axes[index * 2] = travel.x.round() as i16;
        axes[index * 2 + 1] = travel.y.round() as i16;
        (0, axes)
    }

    fn trigger(&self, index: usize, pos: Pos2) -> Raw {
        let track = self.triggers[index];
        let fraction = ((pos.x - track.left()) / track.width()).clamp(0.0, 1.0);
        let mut axes = [0; 6];
        axes[4 + index] =
            ((if index == 0 { 1.0 - fraction } else { fraction }) * 32767.0).round() as i16;
        (0, axes)
    }

    fn pointer(&self, ui: &mut Ui) -> Option<Raw> {
        let id = ui.scope_id().with("controller-preview");
        let mut sample = None;
        let drag = |key: usize, target, cursor| {
            let response = ui
                .interact(target, id.with(key), Sense::drag())
                .on_hover_cursor(cursor);
            // These controls are painted by hand, so egui cannot infer their names.
            response.widget_info(|| {
                let name = match key {
                    0 | 1 => format!(
                        "{}, {}",
                        tr(AXIS_NAMES[key * 2]),
                        tr(AXIS_NAMES[key * 2 + 1])
                    ),
                    2 | 3 => tr(AXIS_NAMES[key + 2]).to_owned(),
                    4 | 5 => tr(BUTTON_NAMES[key + 5]).to_owned(),
                    6 => tr("D-pad").to_owned(),
                    7 => tr("Buttons").to_owned(),
                    _ => tr(BUTTON_NAMES[key - 4]).to_owned(),
                };
                egui::WidgetInfo::labeled(egui::Role::Button, response.enabled(), name)
            });
            if response.is_pointer_button_down_on() {
                response.interact_pointer_pos()
            } else {
                None
            }
        };
        for i in 0..2 {
            let stick = Rect::from_center_size(self.sticks[i], Vec2::splat(27.0 * self.unit));
            if let Some(pos) = drag(i, stick, CursorIcon::Grab) {
                sample = Some(self.stick(i, pos));
            }
            if let Some(pos) = drag(2 + i, self.triggers[i], CursorIcon::ResizeHorizontal) {
                sample = Some(self.trigger(i, pos));
            }
            if drag(4 + i, self.shoulders[i], CursorIcon::PointingHand).is_some() {
                sample = Some((1 << (9 + i), [0; 6]));
            }
        }
        let cross = Rect::from_center_size(self.dpad, Vec2::splat(22.0 * self.unit));
        for (i, pos) in self.menu.iter().enumerate() {
            if drag(
                8 + i,
                Rect::from_center_size(*pos, Vec2::splat(12.0 * self.unit)),
                CursorIcon::PointingHand,
            )
            .is_some()
            {
                sample = Some((1 << (4 + i), [0; 6]));
            }
        }
        if let Some(pos) = drag(6, cross, CursorIcon::PointingHand) {
            let offset = pos - self.dpad;
            let index = if offset.x.abs() > offset.y.abs() {
                if offset.x < 0.0 { 13 } else { 14 }
            } else if offset.y < 0.0 {
                11
            } else {
                12
            };
            sample = Some((1 << index, [0; 6]));
        }
        let center = self.face[0].lerp(self.face[3], 0.5);
        let cluster =
            Rect::from_center_size(center, Vec2::splat((self.face[0].y - center.y) * 3.1));
        if let Some(pos) = drag(7, cluster, CursorIcon::PointingHand) {
            let offset = pos - center;
            let index = if offset.x.abs() > offset.y.abs() {
                if offset.x < 0.0 { 2 } else { 1 }
            } else if offset.y < 0.0 {
                3
            } else {
                0
            };
            sample = Some((1 << index, [0; 6]));
        }
        sample
    }

    pub fn read(
        &self,
        ui: &mut Ui,
        pad: Option<&PadEntry>,
        map: &Mapping,
        settings: PadSettings,
    ) -> Reading {
        let raw = self
            .pointer(ui)
            .or_else(|| pad?.read_raw.as_ref().map(|read| read()))
            .unwrap_or_default();
        Reading::sample(raw, map, settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointer_tracks_a_drag_past_the_rim_then_releases() {
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(320.0, 216.0));
        let geom = Geometry::new(rect, StudioLayout::Xbox);
        let frame = |events| {
            let mut raw = None;
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(rect),
                    events,
                    ..Default::default()
                },
                |ui| {
                    raw = geom.pointer(ui);
                },
            );
            out.textures_delta.clear();
            raw
        };
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: egui::Modifiers::NONE,
        };
        let origin = geom.sticks[0];
        let end = origin + vec2(90.0, 0.0);
        assert_eq!(frame(vec![]), None);
        frame(vec![egui::Event::PointerMoved(origin)]);
        assert_eq!(frame(vec![button(origin, true)]), Some(Raw::default()));
        assert_eq!(
            frame(vec![egui::Event::PointerMoved(end)]).unwrap().1[0],
            32767
        );
        assert_eq!(frame(vec![button(end, false)]), None);
        for (i, pos) in geom.face.into_iter().enumerate() {
            frame(vec![egui::Event::PointerMoved(pos)]);
            assert_eq!(frame(vec![button(pos, true)]).unwrap().0, 1 << i);
            assert_eq!(frame(vec![button(pos, false)]), None);
        }
    }

    #[test]
    fn drag_exercises_the_stream_mapping_in_each_layout() {
        for layout in StudioLayout::ALL {
            let geom = Geometry::new(Rect::from_min_size(Pos2::ZERO, vec2(320.0, 186.0)), layout);
            let mut map = Mapping {
                deadzone: 25,
                trigger_deadzone: 20,
                ..Default::default()
            };
            map.axes = [3, 4, -1, 2, 6, 5];
            let read = |raw| Reading::sample(raw, &map, PadSettings::default());
            let start = geom.sticks[0];
            let small = read(geom.stick(0, start + vec2(2.0, 0.0)));
            assert!(small.stick.0 > 0.0);
            assert_eq!(small.stick.1, 0.0);
            let big = read(geom.stick(0, start + vec2(200.0, 0.0)));
            assert_eq!(big.report.ls, (0, 0));
            assert!(big.report.rs.0 < -32760);
            assert_eq!(
                read(geom.trigger(0, geom.triggers[0].left_center()))
                    .report
                    .rt,
                255
            );
            assert_eq!(
                read(geom.trigger(1, geom.triggers[1].left_center()))
                    .report
                    .lt,
                0
            );
        }
    }

    #[test]
    fn remapped_buttons_override_global_swap_and_neutral_releases_everything() {
        let mut map = Mapping::default();
        map.buttons[2] = Some(BUTTON_MAP[9]);
        let settings = PadSettings {
            swap: true,
            ..Default::default()
        };
        let reading = Reading::sample((5, [0; 6]), &map, settings);
        assert!(reading.down(1) && reading.down(9));
        assert!(!reading.down(0) && !reading.down(2));
        assert_eq!(
            Reading::sample(Raw::default(), &map, settings).report,
            Report::default()
        );
    }
}
