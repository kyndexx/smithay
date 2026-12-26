//! Opt-in discrete VFP changes for the Lenovo Y900 BOE NT36536E panel.

use std::io::{self, Error};
use std::sync::atomic::Ordering;

use drm::control::{
    AtomicCommitFlags, Device, Mode, ModeTypeFlags, PropertyValueSet, atomic::AtomicModeReq, connector,
    framebuffer, property,
};
use std::sync::Arc;

use super::{AtomicDrmSurface, ModeBlob, ModeSource, State};

fn panel_mode(mode: Mode) -> bool {
    let raw = drm_ffi::drm_mode_modeinfo::from(mode);
    let (sync, kind) = match mode.vrefresh() {
        120 => (
            (2586, 2588, 2860),
            ModeTypeFlags::DRIVER | ModeTypeFlags::PREFERRED,
        ),
        60 => ((5446, 5448, 5720), ModeTypeFlags::DRIVER),
        _ => return false,
    };
    mode.size() == (3840, 2560)
        && mode.clock() == 1_434_576
        && mode.hsync() == (4000, 4052, 4180)
        && mode.vsync() == sync
        && mode.hskew() == 0
        && mode.vscan() == 0
        && raw.flags == 0
        && raw.type_ == kind.bits()
}

// A VT handoff may leave the *other* valid timing on this CRTC. Do not
// resubmit a stale transient rate with the first ordinary frame commit.
fn resume_mode(
    observed: &State,
    pending: &State,
    source: ModeSource,
    connector: connector::Handle,
    advertised: &[Mode],
) -> Mode {
    if source == ModeSource::Prepared
        && observed.active
        && pending.active
        && !observed.vrr
        && !pending.vrr
        && observed.connectors.len() == 1
        && observed.connectors.contains(&connector)
        && observed.connectors == pending.connectors
        && observed.mode.vrefresh() != pending.mode.vrefresh()
        && panel_mode(observed.mode)
        && panel_mode(pending.mode)
        && advertised.contains(&observed.mode)
        && advertised.contains(&pending.mode)
    {
        observed.mode
    } else {
        pending.mode
    }
}

// The first frame after handoff or reset may be a page flip. In that case
// both userspace blobs are local copies and neither is the live MODE_ID.
// Only accept the unmodified, automatically prepared copy. An explicit
// use_mode() remains outstanding until a real commit shares its Arc.
fn expected_live_id(current: &State, pending: &State) -> Option<u64> {
    let (a, b) = (current.blob.as_ref()?, pending.blob.as_ref()?);
    let id = match a.source {
        ModeSource::Readback(live) if b.source == ModeSource::Prepared => live?,
        ModeSource::Readback(_) => return None,
        _ if Arc::ptr_eq(a, b) => a.value.into(),
        _ => return None,
    };
    (id != 0).then_some(id)
}

fn settled(current: &State, pending: &State, target: Mode) -> bool {
    // State::eq intentionally omits blob IDs and derived color properties.
    // A same-mode use_mode() can still own a separate pending blob.
    current == pending
        && current.active
        && !current.vrr
        && current.connectors.len() == 1
        && current.resolved_color == pending.resolved_color
        && expected_live_id(current, pending).is_some()
        && current.mode.vrefresh() != target.vrefresh()
        && panel_mode(current.mode)
        && panel_mode(target)
}

fn value(props: &PropertyValueSet, key: property::Handle) -> Option<u64> {
    props.iter().find_map(|(&id, &val)| (id == key).then_some(val))
}

// After a successful commit both states share the candidate. Otherwise
// only the candidate drops, and neither previous owner is disturbed.
fn switch_blob(
    current: &mut State,
    pending: &mut State,
    target: Mode,
    new: Arc<ModeBlob>,
    submit: impl FnOnce(property::Value<'static>) -> io::Result<()>,
) -> io::Result<()> {
    submit(new.value)?;
    current.mode = target;
    pending.mode = target;
    current.blob = Some(new.clone());
    pending.blob = Some(new);
    Ok(())
}

/// Identity of one preflighted Y900 manual mode request. Dropping the ticket
/// releases its references without modifying pending or committed DRM state.
#[must_use]
#[derive(Debug)]
pub struct Y900PendingMode {
    previous: Mode,
    original: Arc<ModeBlob>,
    prepared: Arc<ModeBlob>,
    target: Mode,
    candidate: Arc<ModeBlob>,
}

impl Y900PendingMode {
    fn stage(
        current: &State,
        pending: &mut State,
        target: Mode,
        preflight: impl FnOnce(&mut State) -> io::Result<()>,
    ) -> io::Result<Self> {
        let native =
            |mode: Mode| mode.size() == (3840, 2560) && matches!(mode.vrefresh(), 30 | 60 | 90 | 120 | 144);
        if current != pending
            || !current.active
            || current.vrr
            || current.connectors.len() != 1
            || current.resolved_color != pending.resolved_color
            || expected_live_id(current, pending).is_none()
            || !native(current.mode)
            || !native(target)
            || target == current.mode
        {
            return Err(Error::other("unsettled or unsupported Y900 manual mode"));
        }
        // Readback and prepared blobs may differ at handoff. Keep both
        // identities alive across preflight and any subsequent reset.
        let original = current.blob.clone().unwrap();
        let prepared = pending.blob.clone().unwrap();
        preflight(pending)?;
        Ok(Self {
            previous: current.mode,
            original,
            prepared,
            target,
            candidate: pending.blob.clone().unwrap(),
        })
    }

    fn committed(&self, current: &State) -> bool {
        current.active
            && current.mode == self.target
            && current
                .blob
                .as_ref()
                .is_some_and(|b| Arc::ptr_eq(b, &self.candidate))
    }

    fn cancel(self, current: &State, pending: &mut State) -> bool {
        if !current.active
            || !pending.active
            || current.mode != self.previous
            || pending.mode != self.target
            || !current
                .blob
                .as_ref()
                .is_some_and(|b| Arc::ptr_eq(b, &self.original))
            || !pending
                .blob
                .as_ref()
                .is_some_and(|b| Arc::ptr_eq(b, &self.candidate))
        {
            return false;
        }
        pending.mode = self.previous;
        pending.blob = Some(self.prepared);
        true
    }
}

impl AtomicDrmSurface {
    pub(in crate::backend::drm) fn y900_reset_state(
        &self,
        info: &connector::Info,
    ) -> Result<(), super::Error> {
        self.reset_state_with_mode::<super::super::DrmSurface>(None, |observed, pending, source| {
            if self.active.load(Ordering::SeqCst)
                && info.interface() == connector::Interface::DSI
                && info.interface_id() == 1
                && info.state() == connector::State::Connected
            {
                resume_mode(observed, pending, source, info.handle(), info.modes())
            } else {
                pending.mode
            }
        })
    }

    pub(in crate::backend::drm) fn y900_stage_manual_mode(
        &self,
        target: Mode,
    ) -> io::Result<Y900PendingMode> {
        let compatible = std::fs::read("/sys/firmware/devicetree/base/compatible")?;
        if !compatible.split(|b| *b == 0).any(|id| id == b"lenovo,y900") {
            return Err(Error::other("requires Lenovo Y900"));
        }
        let current = self.state.read().unwrap();
        let mut pending = self.pending.write().unwrap();
        Y900PendingMode::stage(&current, &mut pending, target, |pending| {
            let conn = *current.connectors.iter().next().unwrap();
            let info = self.fd.get_connector(conn, false)?;
            if info.interface() != connector::Interface::DSI
                || info.interface_id() != 1
                || info.state() != connector::State::Connected
                || !info.modes().contains(&current.mode)
                || !info.modes().contains(&target)
                || !self.active.load(Ordering::SeqCst)
            {
                return Err(Error::other("requires active DSI-1 and advertised modes"));
            }
            self.use_mode_locked(pending, target).map_err(Error::other)
        })
    }

    pub(in crate::backend::drm) fn y900_manual_mode_committed(&self, ticket: &Y900PendingMode) -> bool {
        self.active.load(Ordering::SeqCst) && ticket.committed(&self.state.read().unwrap())
    }

    pub(in crate::backend::drm) fn y900_cancel_manual_mode(&self, ticket: Y900PendingMode) -> bool {
        let current = self.state.read().unwrap();
        let mut pending = self.pending.write().unwrap();
        self.active.load(Ordering::SeqCst) && ticket.cancel(&current, &mut pending)
    }

    pub(in crate::backend::drm) fn y900_switch(
        &self,
        target: Mode,
        primary: framebuffer::Handle,
    ) -> io::Result<()> {
        let compatible = std::fs::read("/sys/firmware/devicetree/base/compatible")?;
        if !compatible.split(|b| *b == 0).any(|id| id == b"lenovo,y900") {
            return Err(Error::other("requires Lenovo Y900"));
        }

        // Follow commit() lock order. Fail closed on contention with a flip,
        // a configuration change, or a reset instead of waiting under locks.
        let busy = |_| Error::other("DRM state busy");
        let mut current = self.state.try_write().map_err(busy)?;
        let _planes = self
            .used_planes
            .try_lock()
            .map_err(|_| Error::other("planes busy"))?;
        let mut pending = self.pending.try_write().map_err(busy)?;
        if !self.active.load(Ordering::SeqCst) || !settled(&current, &pending, target) {
            return Err(Error::other("unsettled state or unsupported Y900 transition"));
        }

        let mapping = self
            .prop_mapping
            .try_read()
            .map_err(|_| Error::other("properties busy"))?;
        let mode_id = mapping
            .crtc_prop_handle(self.crtc, "MODE_ID")
            .map_err(Error::other)?;
        let active = mapping
            .crtc_prop_handle(self.crtc, "ACTIVE")
            .map_err(Error::other)?;
        let props = self.fd.get_properties(self.crtc)?;
        let crtc = self.fd.get_crtc(self.crtc)?;
        let vrr = mapping.crtc_prop_handle(self.crtc, "VRR_ENABLED").ok();
        if value(&props, active) != Some(1)
            || value(&props, mode_id) != expected_live_id(&current, &pending)
            || vrr.is_some_and(|key| value(&props, key) != Some(0))
            || crtc.mode() != Some(current.mode)
            || crtc.framebuffer() != Some(primary)
        {
            return Err(Error::other("CRTC no longer matches the committed frame"));
        }

        let conn = *current.connectors.iter().next().unwrap();
        let resources = self.fd.resource_handles()?;
        if !resources.connectors().contains(&conn) {
            return Err(Error::other("missing Y900 connector"));
        }
        for &handle in resources.connectors() {
            let route = mapping
                .conn_prop_handle(handle, "CRTC_ID")
                .map_err(Error::other)?;
            let expected = if handle == conn { u32::from(self.crtc) } else { 0 };
            if value(&self.fd.get_properties(handle)?, route) != Some(expected.into()) {
                return Err(Error::other("requires a single routed Y900 panel"));
            }
        }
        let info = self.fd.get_connector(conn, false)?;
        if info.interface() != connector::Interface::DSI
            || info.interface_id() != 1
            || info.state() != connector::State::Connected
            || !info.modes().contains(&current.mode)
            || !info.modes().contains(&target)
            || !self.active.load(Ordering::SeqCst)
        {
            return Err(Error::other("active DSI-1 must advertise both Y900 modes"));
        }

        let new = ModeBlob::create(self.device_fd(), target, ModeSource::Prepared)?;
        switch_blob(&mut current, &mut pending, target, new, |new| {
            let mut req = AtomicModeReq::new();
            req.add_property(self.crtc, mode_id, new);
            self.fd.atomic_commit(AtomicCommitFlags::empty(), req)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use drm_ffi::drm_mode_modeinfo as RawMode;

    fn panel(hz: u32) -> Mode {
        let (start, total, preferred) = match hz {
            30 => (11166, 11440, ModeTypeFlags::empty()),
            120 => (2586, 2860, ModeTypeFlags::PREFERRED),
            60 => (5446, 5720, ModeTypeFlags::empty()),
            _ => unreachable!(),
        };
        RawMode {
            clock: 1_434_576,
            hdisplay: 3840,
            hsync_start: 4000,
            hsync_end: 4052,
            htotal: 4180,
            vdisplay: 2560,
            vsync_start: start,
            vsync_end: start + 2,
            vtotal: total,
            vrefresh: hz,
            type_: (ModeTypeFlags::DRIVER | preferred).bits(),
            ..Default::default()
        }
        .into()
    }

    type Retired = Arc<std::sync::Mutex<Vec<u64>>>;

    fn blob(id: u64, source: ModeSource, retired: &Retired) -> Arc<ModeBlob> {
        Arc::new(ModeBlob {
            value: property::Value::Blob(id),
            source,
            owner: super::super::ModeOwner::Test(retired.clone()),
        })
    }

    fn state() -> State {
        State {
            active: true,
            mode: panel(120),
            blob: Some(blob(41, ModeSource::Prepared, &Retired::default())),
            vrr: false,
            connectors: [drm::control::from_u32(1).unwrap()].into(),
            color_state: Default::default(),
            resolved_color: Default::default(),
        }
    }

    #[test]
    fn vt_resume_adopts_only_the_live_pair_on_the_same_active_route() {
        let modes = [panel(60), panel(120)];
        let conn = drm::control::from_u32(1).unwrap();
        for (old, live) in [(modes[0], modes[1]), (modes[1], modes[0])] {
            let mut pending = state();
            pending.mode = old;
            let mut observed = pending.clone();
            observed.mode = live;
            observed.blob = Some(blob(40, ModeSource::Readback(Some(99)), &Retired::default()));
            let select = |state: &State| resume_mode(state, &pending, ModeSource::Prepared, conn, &modes);
            assert_eq!(select(&observed), live);
            assert_eq!(
                resume_mode(&observed, &pending, ModeSource::Explicit, conn, &modes),
                old
            );
            assert_eq!(
                resume_mode(&observed, &pending, ModeSource::Prepared, conn, &[old]),
                old
            );
            let mut other = observed.clone();
            other.mode = panel(30);
            assert_eq!(
                resume_mode(&other, &pending, ModeSource::Prepared, conn, &[old, other.mode]),
                old
            );
            other = observed.clone();
            other.connectors.insert(drm::control::from_u32(2).unwrap());
            assert_eq!(select(&other), old);
            other.connectors.remove(&conn);
            assert_eq!(select(&other), old);
            other = observed.clone();
            other.active = false;
            assert_eq!(select(&other), old);
            other = observed.clone();
            other.vrr = true;
            assert_eq!(select(&other), old);

            pending.mode = select(&observed);
            pending.blob = Some(blob(42, ModeSource::Prepared, &Retired::default()));
            assert!(settled(&observed, &pending, old));
            assert_eq!(expected_live_id(&observed, &pending), Some(99));
        }
    }

    fn manual(current: &State, pending: &mut State, retired: &Retired) -> Y900PendingMode {
        Y900PendingMode::stage(current, pending, panel(30), |p| {
            p.mode = panel(30);
            p.blob = Some(blob(43, ModeSource::Explicit, retired));
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn manual_preflight_failure_preserves_original() {
        let current = state();
        let mut pending = current.clone();
        let result = Y900PendingMode::stage(&current, &mut pending, panel(30), |_| {
            Err(Error::other("TEST_ONLY rejected"))
        });
        assert!(result.is_err());
        assert!(settled(&current, &pending, panel(60)));
        pending.active = false;
        assert!(Y900PendingMode::stage(&current, &mut pending, panel(30), |_| unreachable!()).is_err());
    }

    #[test]
    fn manual_real_commit_prevents_cancel_and_releases_previous() {
        let retired = Retired::default();
        let mut current = state();
        current.blob = Some(blob(41, ModeSource::Prepared, &retired));
        let mut pending = current.clone();
        let ticket = manual(&current, &mut pending, &retired);
        assert!(!ticket.committed(&current));
        current = pending.clone();
        assert!(ticket.committed(&current));
        assert!(!ticket.cancel(&current, &mut pending));
        assert_eq!(*retired.lock().unwrap(), [41]);
        assert_eq!(expected_live_id(&current, &pending), Some(43));
        drop((current, pending));
        assert_eq!(*retired.lock().unwrap(), [41, 43]);
    }

    #[test]
    fn manual_failed_commit_restores_readback_pair_only() {
        let retired = Retired::default();
        let mut current = state();
        current.blob = Some(blob(41, ModeSource::Readback(Some(99)), &retired));
        let mut pending = current.clone();
        pending.blob = Some(blob(42, ModeSource::Prepared, &retired));
        let ticket = manual(&current, &mut pending, &retired);
        pending.resolved_color.max_bpc = Some(8);
        assert!(ticket.cancel(&current, &mut pending));
        assert_eq!(pending.resolved_color.max_bpc, Some(8));
        assert_eq!(pending.mode, current.mode);
        assert_eq!(pending.mode_value(), property::Value::Blob(42));
        assert_eq!(expected_live_id(&current, &pending), Some(99));
        assert_eq!(*retired.lock().unwrap(), [43]);
        drop((current, pending));
        assert_eq!(*retired.lock().unwrap(), [43, 41, 42]);
    }

    #[test]
    fn manual_stale_ticket_cannot_cancel_replacement_or_reset() {
        for reset in [false, true] {
            let retired = Retired::default();
            let mut current = state();
            let mut pending = current.clone();
            let ticket = manual(&current, &mut pending, &retired);
            if reset {
                current.blob = Some(blob(44, ModeSource::Readback(Some(99)), &retired));
            } else {
                pending.blob = Some(blob(45, ModeSource::Explicit, &retired));
                assert!(!ticket.committed(&pending));
            }
            assert!(!ticket.cancel(&current, &mut pending));
            assert_eq!(pending.mode, panel(30));
            assert_eq!(
                pending.mode_value(),
                property::Value::Blob(if reset { 43 } else { 45 })
            );
        }
    }

    #[test]
    fn requires_exact_panel_timings() {
        let s = state();
        assert!(settled(&s, &s, panel(60)));
        assert!(!settled(&s, &s, panel(120)));
        let raw = RawMode::from(panel(60));
        for invalid in [
            RawMode {
                clock: raw.clock - 1,
                ..raw
            },
            RawMode {
                hsync_start: 3999,
                ..raw
            },
            RawMode {
                vsync_end: 5447,
                ..raw
            },
            RawMode { vtotal: 8580, ..raw },
            RawMode { vrefresh: 30, ..raw },
            RawMode { hskew: 1, ..raw },
            RawMode { vscan: 1, ..raw },
            RawMode { flags: 1, ..raw },
            RawMode { type_: 0, ..raw },
        ] {
            assert!(!settled(&s, &s, invalid.into()));
        }
    }

    #[test]
    fn rejects_pending_or_incompatible_state() {
        let s = state();
        let target = panel(60);
        let mut p = s.clone();
        p.blob = Some(blob(42, ModeSource::Explicit, &Retired::default()));
        assert!(!settled(&s, &p, target));
        p = s.clone();
        p.resolved_color.max_bpc = Some(10);
        assert!(!settled(&s, &p, target));
        p = s.clone();
        p.mode = target;
        assert!(!settled(&s, &p, target));
        p = s.clone();
        p.active = false;
        assert!(!settled(&p, &p, target));
        p = s.clone();
        p.vrr = true;
        assert!(!settled(&p, &p, target));
        p = s.clone();
        p.connectors.insert(drm::control::from_u32(2).unwrap());
        assert!(!settled(&p, &p, target));
    }

    #[test]
    fn rejected_commit_releases_only_candidate_and_preserves_state() {
        let mut current = state();
        let mut pending = current.clone();
        let retired = Retired::default();
        let result = switch_blob(
            &mut current,
            &mut pending,
            panel(60),
            blob(42, ModeSource::Prepared, &retired),
            |_| Err(io::ErrorKind::InvalidInput.into()),
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert_eq!(*retired.lock().unwrap(), [42]);
        assert_eq!(expected_live_id(&current, &pending), Some(41));
        assert!(settled(&current, &pending, panel(60)));
    }

    #[test]
    fn inherited_mode_never_releases_the_foreign_live_id() {
        let retired = Retired::default();
        let mut current = state();
        current.blob = Some(blob(41, ModeSource::Readback(Some(99)), &retired));
        let mut pending = current.clone();
        pending.blob = Some(blob(42, ModeSource::Prepared, &retired));
        assert_eq!(expected_live_id(&current, &pending), Some(99));
        assert!(settled(&current, &pending, panel(60)));

        switch_blob(
            &mut current,
            &mut pending,
            panel(60),
            blob(43, ModeSource::Prepared, &retired),
            |_| Err(io::ErrorKind::InvalidInput.into()),
        )
        .unwrap_err();
        assert_eq!(*retired.lock().unwrap(), [43]);
        assert_eq!(expected_live_id(&current, &pending), Some(99));

        for (hz, id) in [(60, 44), (120, 45)] {
            let target = panel(hz);
            assert!(settled(&current, &pending, target));
            switch_blob(
                &mut current,
                &mut pending,
                target,
                blob(id, ModeSource::Prepared, &retired),
                |value| {
                    assert_eq!(value, property::Value::Blob(id));
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(current.mode, target);
            assert_eq!(pending.mode, target);
            assert_eq!(expected_live_id(&current, &pending), Some(id));
        }
        assert_eq!(*retired.lock().unwrap(), [43, 41, 42, 44]);
        drop((current, pending));
        assert_eq!(*retired.lock().unwrap(), [43, 41, 42, 44, 45]);
    }

    #[test]
    fn repeated_user_requests_survive_reset_until_committed() {
        let retired = Retired::default();
        let mut current = state();
        current.blob = Some(blob(40, ModeSource::Readback(None), &retired));
        let mut pending = current.clone();
        pending.blob = Some(blob(41, ModeSource::Prepared, &retired));
        assert!(!settled(&current, &pending, panel(60)));

        for id in [42, 43] {
            pending.blob = Some(blob(id, ModeSource::Explicit, &retired));
            assert!(!settled(&current, &pending, panel(60)));
        }
        assert_eq!(*retired.lock().unwrap(), [41, 42]);
        let source = current.reset_source(&pending);
        assert_eq!(source, ModeSource::Explicit);
        current.blob = Some(blob(44, ModeSource::Readback(Some(99)), &retired));
        pending.blob = Some(blob(45, source, &retired));
        assert!(!settled(&current, &pending, panel(60)));
        assert_eq!(*retired.lock().unwrap(), [41, 42, 40, 43]);

        current = pending.clone();
        assert_eq!(current.reset_source(&pending), ModeSource::Prepared);
        assert!(settled(&current, &pending, panel(60)));
        assert_eq!(expected_live_id(&current, &pending), Some(45));
        drop((current, pending));
        assert_eq!(*retired.lock().unwrap(), [41, 42, 40, 43, 44, 45]);
    }
}
