//! One bounded half-resolution trial for a dedicated test session on the Y900.
use std::{
    io::{self, Error},
    os::fd::AsRawFd,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use crate::backend::drm::{DrmDeviceFd, gbm::GbmFramebuffer};
use drm::control::{Device as _, PropertyValueSet};

use super::*;

type State = PlaneState<GbmBuffer, GbmFramebuffer>;
const FULL: (i32, i32) = (3840, 2560);
const HALF: (i32, i32) = (1920, 1280);
static ATTEMPTED: AtomicBool = AtomicBool::new(false);

/// Owns both framebuffer references until the caller confirms restoration.
/// Drop on cancellation. Never reuse across a session, reset or lock boundary.
/// No Drop handler attempts to put old pixels back on screen.
#[derive(Debug)]
#[must_use]
pub struct Y900HalfTicket {
    native: State,
    half: State,
    mode_id: u64,
    deadline: Instant,
    held: bool,
    restore_attempted: bool,
    restore_submitted: bool,
}

fn require(ok: bool, reason: &'static str) -> io::Result<()> {
    if ok { Ok(()) } else { Err(Error::other(reason)) }
}

fn parameter(key: &str) -> io::Result<String> {
    std::fs::read_to_string(format!("/sys/module/msm/parameters/{key}"))
}

pub(super) fn checks() -> io::Result<u64> {
    parameter("y900_2x_checks")?.trim().parse().map_err(Error::other)
}

fn health() -> io::Result<()> {
    require(
        parameter("y900_test_only_safe")?.trim() == "Y"
            && parameter("y900_dfps")?.trim() == "N"
            && parameter("y900_dfps_fault")?.trim() == "N"
            && parameter("y900_dfps_switches")?.trim() == "0",
        "Y900 incompatible kernel or timing experiment",
    )
}

fn opt_in() -> io::Result<()> {
    require(
        std::env::var("NIRI_Y900_HALF_LAB").as_deref() == Ok("1920x1280")
            && [
                "NIRI_Y900_DFPS",
                "NIRI_Y900_TEST_ONLY",
                "NIRI_Y900_RENDER_SCRATCH",
            ]
            .iter()
            .all(|key| std::env::var_os(key).is_none())
            && std::fs::read_to_string("/etc/tb522fu/board")?.trim() == "lenovo-tb522fu"
            && std::fs::read("/sys/firmware/devicetree/base/compatible")?
                .split(|b| *b == 0)
                .any(|id| id == b"lenovo,y900"),
        "missing isolated Y900 half-resolution opt-in",
    )?;
    health()
}

fn prop(fd: &DrmDeviceFd, props: &PropertyValueSet, name: &str) -> io::Result<u64> {
    for (&key, &value) in props.iter() {
        if fd.get_property(key)?.name().to_bytes() == name.as_bytes() {
            return Ok(value);
        }
    }
    Err(Error::other(format!("missing KMS property {name}")))
}

fn geometry(src: (i32, i32)) -> [u64; 8] {
    [
        0,
        0,
        (src.0 as u64) << 16,
        (src.1 as u64) << 16,
        0,
        0,
        FULL.0 as u64,
        FULL.1 as u64,
    ]
}

// Check the live KMS routing rather than trusting only the compositor's cache.
fn live(drm: &DrmSurface, fb: framebuffer::Handle, src: (i32, i32)) -> io::Result<u64> {
    health()?;
    live_route(drm, fb, src)
}

pub(super) fn live_route(drm: &DrmSurface, fb: framebuffer::Handle, src: (i32, i32)) -> io::Result<u64> {
    require(
        drm.is_active()
            && !drm.is_legacy()
            && !drm.commit_pending()
            && !drm.vrr_enabled()
            && drm.current_color_state().hdr_metadata.is_none()
            && drm.plane_info().type_ == PlaneType::Primary,
        "unsettled or ineligible Y900 scanout",
    )?;
    let mode = drm.current_mode();
    let raw = drm_ffi::drm_mode_modeinfo::from(mode);
    let kind = drm::control::ModeTypeFlags::DRIVER | drm::control::ModeTypeFlags::PREFERRED;
    let fd = drm.device_fd();
    let crtc = fd.get_crtc(drm.crtc())?;
    let props = fd.get_properties(drm.crtc())?;
    let id = prop(fd, &props, "MODE_ID")?;
    require(
        id != 0
            && prop(fd, &props, "ACTIVE")? == 1
            && prop(fd, &props, "VRR_ENABLED")? == 0
            && crtc.mode() == Some(mode)
            && crtc.framebuffer() == Some(fb)
            && mode.vrefresh() == 120
            && mode.size() == (3840, 2560)
            && mode.clock() == 1_434_576
            && mode.hsync() == (4000, 4052, 4180)
            && mode.vsync() == (2586, 2588, 2860)
            && mode.hskew() == 0
            && mode.vscan() == 0
            && raw.flags == 0
            && raw.type_ == kind.bits(),
        "unexpected Y900 CRTC timing or framebuffer",
    )?;
    let mut routes = drm.current_connectors().into_iter();
    let conn = routes.next().ok_or_else(|| Error::other("no Y900 connector"))?;
    let info = fd.get_connector(conn, false)?;
    let resources = fd.resource_handles()?;
    require(
        routes.next().is_none()
            && info.interface() == connector::Interface::DSI
            && info.interface_id() == 1
            && info.state() == connector::State::Connected
            && info.modes().contains(&mode)
            && resources.connectors().contains(&conn),
        "expected single Y900 DSI-1",
    )?;
    for &handle in resources.connectors() {
        let expected = if handle == conn { u32::from(drm.crtc()) } else { 0 };
        require(
            prop(fd, &fd.get_properties(handle)?, "CRTC_ID")? == u64::from(expected),
            "unexpected connector route",
        )?;
    }
    let mut found = false;
    for handle in fd.plane_handles()? {
        let plane = fd.get_plane(handle)?;
        if plane.crtc().is_some() {
            require(
                !found
                    && plane.crtc() == Some(drm.crtc())
                    && handle == drm.plane()
                    && plane.framebuffer() == Some(fb),
                "unexpected secondary plane or FB",
            )?;
            found = true;
        }
    }
    require(found, "missing active primary")?;
    let props = fd.get_properties(drm.plane())?;
    let names = [
        "SRC_X", "SRC_Y", "SRC_W", "SRC_H", "CRTC_X", "CRTC_Y", "CRTC_W", "CRTC_H",
    ];
    for (name, expected) in names.into_iter().zip(geometry(src)) {
        require(
            prop(fd, &props, name)? == expected,
            "unexpected live plane rectangle",
        )?;
    }
    Ok(id)
}

fn same_mode(expected: u64, observed: u64) -> io::Result<()> {
    require(expected != 0 && observed == expected, "changed Y900 MODE_ID")
}

fn checked_candidate(half: bool, before: u64, after: u64) -> io::Result<()> {
    require(
        if half { after > before } else { after == before },
        "unexpected Y900 VIG validation count",
    )
}

impl<D: AsFd + Clone + 'static, U> DrmCompositor<GbmAllocator<D>, GbmFramebufferExporter<D>, U, D> {
    fn y900_check_frame(&self, expected: &State, src: (i32, i32), mode_id: u64) -> io::Result<()> {
        require(
            !self.reset_pending
                && self.pending_frame.is_none()
                && self.queued_frame.is_none()
                && self.next_frame.is_none()
                && self
                    .current_frame
                    .planes
                    .iter()
                    .all(|(handle, state)| *handle == self.surface.plane() || state.config.is_none()),
            "Y900 frame queue not settled",
        )?;
        let current = self
            .current_frame
            .plane_buffer(self.surface.plane())
            .ok_or_else(|| Error::other("no Y900 primary buffer"))?;
        let expected = expected
            .buffer()
            .ok_or_else(|| Error::other("incomplete Y900 ticket"))?;
        require(Arc::ptr_eq(&current.fb.0, &expected.fb.0), "stale Y900 ticket")?;
        same_mode(mode_id, live(&self.surface, *current.as_ref(), src)?)
    }

    fn y900_submit(&mut self, ticket: &Y900HalfTicket, half: bool, user_data: U) -> io::Result<()> {
        let (old, src, new) = if half {
            (&ticket.native, FULL, &ticket.half)
        } else {
            (&ticket.half, HALF, &ticket.native)
        };
        self.y900_check_frame(old, src, ticket.mode_id)?;
        let mut frame = FrameState::from_planes(self.surface.plane(), &self.planes);
        let before = checks()?;
        frame
            .test_state(&self.surface, false, self.surface.plane(), new.clone(), false)
            .map_err(Error::other)?;
        checked_candidate(half, before, checks()?)?;
        self.y900_check_frame(old, src, ticket.mode_id)?;
        // A blocked render or TEST_ONLY can outlive the caller's event-loop timer.
        // Reserve a 120 ms observation plus time to validate and restore.
        let reserve = if half { 220 } else { 0 };
        require(
            Instant::now() + Duration::from_millis(reserve) < ticket.deadline,
            "expired Y900 flip",
        )?;

        // Keep submit()'s normal pending-frame lifetime but never dispatch
        // through its commit_pending() -> commit() modesetting branch.
        frame
            .page_flip(&self.surface, false, true, true)
            .map_err(Error::other)?;
        self.pending_frame = Some(PendingFrame { frame, user_data });
        Ok(())
    }

    /// Recompose a filtered, static lab scene at half resolution and queue one
    /// primary-only page flip. Caller must suppress render-ahead and ordinary
    /// frames for this bounded trial, and provide no client presentation claims.
    /// Only call verification after the corresponding frame_submitted event.
    pub fn y900_queue_half<R, E>(
        &mut self,
        renderer: &mut R,
        scale: f64,
        transform: Transform,
        elements: &[E],
        deadline: Instant,
        user_data: U,
    ) -> io::Result<Y900HalfTicket>
    where
        R: Renderer + Bind<Dmabuf>,
        E: RenderElement<R>,
    {
        opt_in()?;
        let deadline = deadline.min(Instant::now() + Duration::from_millis(500));
        require(
            !ATTEMPTED.swap(true, Ordering::Relaxed),
            "Y900 trial already attempted",
        )?;
        let (fb, format) = self
            .idle_composited_primary()
            .ok_or_else(|| Error::other("Y900 primary not idle or composited"))?;
        let mode_id = live(&self.surface, fb, FULL)?;
        let mut allocator = self.swapchain.allocator.clone();
        require(
            format.code == DrmFourcc::Argb8888
                && format.modifier != DrmModifier::Invalid
                && allocator.as_fd().as_raw_fd() == self.surface.device_fd().as_raw_fd(),
            "expected same-fd AR24 with explicit modifier",
        )?;
        let mut native = self
            .current_frame
            .plane_state(self.surface.plane())
            .ok_or_else(|| Error::other("missing Y900 primary"))?
            .clone();
        let config = native
            .config
            .as_mut()
            .ok_or_else(|| Error::other("missing Y900 plane config"))?;
        let props = config.properties;
        require(
            props.src == Rectangle::from_size(Size::<i32, BufferCoords>::from(FULL)).to_f64()
                && props.dst == Rectangle::from_size(FULL.into())
                && props.transform == Transform::Normal
                && props.alpha == 1.0
                && props.format == format,
            "expected identity native scanout",
        )?;
        // Never replay a previous acquire fence or FB_DAMAGE_CLIPS on restore.
        config.damage_clips = None;
        config.sync = None;
        native.skip = false;
        native.needs_test = true;

        let bo = allocator.create_buffer(HALF.0 as u32, HALF.1 as u32, format.code, &[format.modifier])?;
        require(bo.format() == format, "allocator changed Y900 format")?;
        y900_render_scratch(renderer, &bo, scale, transform, elements)?;
        let framebuffer = GbmFramebuffer::y900_explicit(self.surface.device_fd(), &bo)?;
        let half = State {
            skip: false,
            needs_test: true,
            element_state: None,
            config: Some(PlaneConfig {
                properties: PlaneProperties {
                    src: Rectangle::from_size(bo.size()).to_f64(),
                    ..props
                },
                buffer: DrmScanoutBuffer {
                    buffer: ScanoutBuffer::Y900Half(Arc::new(bo)),
                    fb: CachedDrmFramebuffer::new(DrmFramebuffer::Gbm(framebuffer)),
                },
                damage_clips: None,
                sync: None,
                plane_claim: config.plane_claim.clone(),
            }),
        };
        let ticket = Y900HalfTicket {
            native,
            half,
            mode_id,
            deadline,
            held: false,
            restore_attempted: false,
            restore_submitted: false,
        };
        self.y900_submit(&ticket, true, user_data)?;
        Ok(ticket)
    }

    /// Require the half-size FB, source rectangle and unchanged native timing.
    pub fn y900_verify_half(&self, ticket: &Y900HalfTicket) -> io::Result<()> {
        require(!ticket.restore_attempted, "Y900 restore already attempted")?;
        self.y900_check_frame(&ticket.half, HALF, ticket.mode_id)
    }

    /// A separate opt-in permits one static power measurement after the
    /// first verified presentation. Never extend an outstanding submission.
    pub fn y900_hold_static(&self, ticket: &mut Y900HalfTicket) -> io::Result<()> {
        let interval = match (
            std::env::var_os("NIRI_Y900_STATIC_POWER"),
            std::env::var_os("NIRI_Y900_PORTRAIT"),
        ) {
            (Some(value), None) if value == "168" => 168_500,
            (None, Some(value)) if value == "90" => 12_500,
            _ => return Err(Error::other("unexpected Y900 hold profile")),
        };
        require(
            !ticket.held && Instant::now() < ticket.deadline,
            "unexpected Y900 static hold",
        )?;
        self.y900_verify_half(ticket)?;
        ticket.held = true;
        ticket.deadline = Instant::now() + Duration::from_millis(interval);
        Ok(())
    }

    /// Queue the saved native primary once, after a confirmed half-size flip.
    /// Only valid on the original unlocked, uninterrupted test page.
    pub fn y900_queue_native(&mut self, ticket: &mut Y900HalfTicket, user_data: U) -> io::Result<()> {
        require(
            !std::mem::replace(&mut ticket.restore_attempted, true),
            "Y900 restore already attempted",
        )?;
        if ticket.held {
            ticket.deadline = ticket.deadline.min(Instant::now() + Duration::from_millis(500));
        }
        self.y900_submit(ticket, false, user_data)?;
        ticket.restore_submitted = true;
        Ok(())
    }

    /// Verify retirement of the half-size frame before releasing the ticket.
    pub fn y900_verify_native(&mut self, ticket: &Y900HalfTicket) -> io::Result<()> {
        require(ticket.restore_submitted, "Y900 restore not submitted")?;
        self.y900_check_frame(&ticket.native, FULL, ticket.mode_id)?;
        self.reset_buffer_ages();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_is_fixed_point_and_destination_stays_native() {
        assert_eq!(geometry(HALF), [0, 0, 1920 << 16, 1280 << 16, 0, 0, 3840, 2560]);
        assert_eq!(geometry(FULL), [0, 0, 3840 << 16, 2560 << 16, 0, 0, 3840, 2560]);
    }

    #[test]
    fn only_half_candidate_can_advance_vig_checks() {
        assert!(checked_candidate(true, 8, 9).is_ok());
        assert!(checked_candidate(true, 8, 8).is_err());
        assert!(checked_candidate(true, u64::MAX, 0).is_err());
        assert!(checked_candidate(false, 9, 9).is_ok());
        assert!(checked_candidate(false, 9, 10).is_err());
    }

    #[test]
    fn timing_blob_must_survive_both_flips() {
        assert!(same_mode(1, 1).is_ok());
        assert!(same_mode(1, 2).is_err());
        assert!(same_mode(0, 0).is_err());
    }
}
