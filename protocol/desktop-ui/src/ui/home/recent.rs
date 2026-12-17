//! Recently played on Home. Keep the whole cover and the game's own PC together, with
//! separate targets for opening its page, starting it and opening its menu.

use super::*;
use crate::ui::chrome::{capsule_width, control_capsule, icon_capsule};
use crate::ui::store_badges::{self, StoreKind};

const HEIGHT: f32 = 144.0;
const ACTION: f32 = 48.0;
const INSET: f32 = 12.0;
/// The widest a card gets on a wide window.
pub(super) const WIDEST: f32 = 500.0;

pub(super) struct RecentCard<'a> {
    pub key: String,
    pub host: u64,
    pub app: u32,
    pub title: &'a str,
    pub entry: Option<&'a console::Entry>,
    pub playing: Option<console::Playing>,
}

/// Fit three at 960 px. Balance two rows when a fourth column would leave one game alone.
pub(super) fn card_width(width: f32, count: usize, widest: f32) -> f32 {
    let fit = ((width + CARD_GAP) / (280.0 + CARD_GAP)).floor().max(1.0) as usize;
    let rows = count.div_ceil(fit);
    let columns = count.div_ceil(rows) as f32;
    ((width + CARD_GAP) / columns - CARD_GAP).floor().min(widest)
}

impl Launcher {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn recent_card(
        &mut self,
        ui: &mut Ui,
        view: &View<'_>,
        source: &Source<'_>,
        item: &RecentCard<'_>,
        width: f32,
        first: bool,
        commands: &mut Vec<Command>,
    ) {
        let Some(host) = view.hosts.get(item.host) else { return };
        let id = Id::unique(("recent-card", item.host, item.app));
        let (rect, _) = ui.allocate_exact_size(vec2(width, HEIGHT), Sense::hover());
        // Keep the focus target above Play. If it contains Play, egui's directional
        // navigation skips the nested control and jumps straight to the next shelf.
        // The lower half of the cover is still a pointer target for the game's page.
        let split = rect.bottom() - INSET - ACTION - space::S;
        let card = ui.interact(rect.with_max_y(split), id, Sense::click())
            .union(ui.interact(rect.with_min_y(split), id.with("lower"), Sense::CLICK))
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        // Leave the bottom edge clear for the controller's Go / Options hints.
        let reveal = |r: &Response| r.clone().with_new_rect(rect.with_max_y(rect.bottom() + 72.0));
        if let Some(entry) = item.entry {
            self.focus_card(&reveal(&card), &item.key, &entry.key, first);
        } else {
            self.focus_item(&reveal(&card), &item.key, first);
        }
        let copy = item.entry.and_then(|e| e.copies.iter().find(|c| c.host == item.host && c.app_id == item.app));
        let has_cover = copy.is_some_and(|c| c.has_cover);
        let art = shown_cover_art(view, item.host, item.app, has_cover);
        let playing = item.playing.is_some();
        let fact = match item.playing {
            Some(console::Playing::Running) => Some(tr("Running").to_owned()),
            Some(console::Playing::Suspended) => Some(tr("Suspended").to_owned()),
            None if !source.online => Some(tr("Offline").to_owned()),
            None => copy.and_then(|c| c.playtime_minutes).and_then(hero_stage::format_playtime),
        };
        let line = fact.as_ref().map_or_else(|| source.name.to_owned(), |f| format!("{} · {f}", source.name));
        let said = format!("{}, {line}", item.title);
        card.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &said));
        let inner = rect.shrink(INSET);
        let image = Rect::from_min_size(inner.min, vec2(inner.height() * t::COVER_ASPECT, inner.height()));
        let left = image.right() + space::L;
        if ui.is_rect_visible(rect.expand(8.0)) {
            let painter = ui.painter_at(rect.expand(8.0));
            card_fill(&painter, rect, &card);
            paint_cover(ui, image, Id::unique(("cover-in", item.host, item.app)), item.title, art, playing);
            if has_cover {
                request_cover(ui, view, item.host, item.app, &card, commands);
            }
            let words = Rect::from_min_max(pos2(left, inner.top()), inner.max).expand2(vec2(CARD_PAD, 0.0));
            let stacked = fact.as_deref().filter(|_| width < 330.0);
            let title_y = if stacked.is_some() { 12.0 } else { 17.0 };
            let meta_y = if stacked.is_some() { 34.0 } else { 44.0 };
            let title_cut = card_line(&painter, words, title_y, item.title, bold(text::CARD_TITLE), *ON_SURFACE);
            let store = StoreKind::from_key(copy.and_then(|c| c.store.as_deref()));
            let mark = Rect::from_min_size(pos2(left, inner.top() + meta_y - 8.0), Vec2::splat(16.0));
            store_badges::paint_glyph(&painter, mark, store, *ON_SURFACE_VARIANT);
            let meta = words.with_min_x(words.left() + 22.0);
            let primary = if stacked.is_some() { source.name } else { &line };
            let line_cut = card_line(&painter, meta, meta_y, primary, regular(text::LABEL), *ON_SURFACE_VARIANT);
            if let Some(when) = stacked {
                card_line(&painter, meta, 54.0, when, regular(text::LABEL), *ON_SURFACE_VARIANT);
            }
            if title_cut || line_cut {
                card.clone().on_hover_text(&said);
            }
            focus_ring(ui, rect, &card, radius::PANEL);
        }
        let page = Screen::Game { host: item.host, app: item.app };
        if card.clicked() {
            self.open(page);
        }
        let dots_rect = Rect::from_min_size(inner.max - Vec2::splat(ACTION), Vec2::splat(ACTION));
        let menu = Dialog::GameMenu { host: item.host, game: GameTarget::Library { app: item.app, favourite: false } };
        // Resolve the original app on activation. No app-list fetches or classic app-list
        // projections for games the player is only browsing.
        let playable = source.online && source.paired && !matches!(host.apps, Apps::Failed(_))
            && if playing {
                source.library.is_some_and(|l| l.games.iter().any(|g| g.app_id == item.app))
                    && console::detail(source, item.app, host.native_api()).can_start
            } else {
                copy.is_some_and(|c| c.installed)
            };
        let (action, icon) = if !playable {
            (en("Details"), Icon::Info)
        } else if playing {
            (en("Resume"), Icon::Play)
        } else {
            (en("Play"), Icon::Play)
        };
        let waiting = self.playing_soon(item.host, item.app);
        // Both buttons are immediately below the card's heading. Break the tie in
        // favour of its primary action, including when a translation needs an icon.
        if card.has_focus() && !waiting && ui.input(|i| i.key_pressed(Key::ArrowDown)) {
            ui.memory_mut(|m| {
                m.move_focus(egui::FocusDirection::None);
                m.request_focus(id.with("play"));
            });
        }
        let label = if waiting { tr("Loading…") } else { tr(action) };
        let room = dots_rect.left() - INSET - left;
        let wanted = capsule_width(ui, label);
        let action_w = if wanted <= room { wanted } else { ACTION };
        let button_rect = Rect::from_min_size(pos2(left, dots_rect.top()), vec2(action_w, ACTION));
        let spoken = format!("{label}, {}", item.title);
        let button = if wanted <= room {
            control_capsule(ui, button_rect, id.with("play"), icon, label, &spoken, !waiting)
        } else {
            icon_capsule(ui, button_rect, id.with("play"), icon, &spoken, !waiting)
        };
        let action_key = format!("{}:play", item.key);
        self.focus_item(&reveal(&button), &action_key, false);
        if button.clicked() {
            let game = source.library.and_then(|l| l.games.iter().find(|g| g.app_id == item.app));
            let launch = game.filter(|_| playable).map(|g| (g, self.play_state(host, source, g)));
            if let Some((game, state)) = launch.filter(|(_, state)| state.could_play(host)) {
                self.press_play(host, game, &state, commands);
            } else {
                self.open(page);
            }
        }
        let dots = icon_capsule(ui, dots_rect, id.with("options"), Icon::Dots, &format!("{}, {}", tr("Options"), item.title), true);
        let options_key = format!("{}:options", item.key);
        self.focus_item(&reveal(&dots), &options_key, false);
        if let Some(anchor) = menu_request_going(ui, &button, None, action) {
            self.open_menu(menu, anchor, action_key);
        } else if let Some(anchor) = menu_request(ui, &card, Some(&dots)) {
            self.open_menu(menu, anchor, if dots.has_focus() { options_key } else { item.key.clone() });
        }
    }
}
