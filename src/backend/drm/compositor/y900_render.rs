//! Optional primary-only swapchain for the Y900. The DRM mode, client
//! coordinates and input mapping stay native throughout.
use std::io::{self, Error};

use crate::backend::renderer::element::utils::RescaleRenderElement;

use super::*;

const FULL: (i32, i32) = (3840, 2560);
const HALF: (i32, i32) = (1920, 1280);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Target {
    Native,
    Half,
    // One primary-only, tested native flip before allowing overlays again.
    Restoring,
}

impl Target {
    fn size(self) -> (i32, i32) {
        if self == Self::Half { HALF } else { FULL }
    }

    fn scene<E: Element>(self, elements: &[E]) -> Vec<RescaleRenderElement<&E>> {
        let factor = if self == Self::Half { 0.5 } else { 1.0 };
        elements
            .iter()
            .map(|e| RescaleRenderElement::from_element(e, (0, 0).into(), factor))
            .collect()
    }
}

fn compatible(old: DrmFormat, new: DrmFormat) -> bool {
    old == new && old.code == DrmFourcc::Argb8888 && old.modifier != DrmModifier::Invalid
}

impl<A, F, U, G> DrmCompositor<A, F, U, G>
where
    A: Allocator,
    A::Error: std::error::Error + Send + Sync,
    A::Buffer: AsDmabuf,
    <A::Buffer as AsDmabuf>::Error: std::error::Error + Send + Sync + Debug,
    F: ExportFramebuffer<A::Buffer>,
    F::Framebuffer: Debug + Send + Sync + 'static,
    F::Error: std::error::Error + Send + Sync,
    G: AsFd + Clone,
{
    /// True while rendering new frames into a 1920 × 1280 swapchain.
    pub fn y900_half_render(&self) -> bool {
        self.y900_render == Target::Half
    }

    /// True after the half-size swapchain primary reached frame_submitted.
    pub fn y900_half_presented(&self) -> bool {
        self.current_frame
            .plane_state(self.surface.plane())
            .and_then(|p| p.config.as_ref())
            .is_some_and(|p| {
                matches!(&p.buffer.buffer, ScanoutBuffer::Swapchain(_))
                    && p.properties.src
                        == Rectangle::from_size(Size::<i32, BufferCoords>::from(HALF)).to_f64()
                    && p.properties.dst == Rectangle::from_size(FULL.into())
            })
    }

    /// Resize only the compositor target. Call on an idle, single-panel,
    /// fixed 120 Hz Y900 after a native AR24 composited frame. Queue a
    /// redraw after changing targets. Use normal elements and queue_frame,
    /// with no render-ahead. Disable before timing, HDR or topology changes.
    /// On a render or flip error, disable and redraw the live scene natively.
    pub fn y900_set_half_render(&mut self, enabled: bool) -> io::Result<()> {
        if self.y900_half_render() == enabled {
            return Ok(());
        }
        if self.pending_frame.is_some() || self.queued_frame.is_some() || self.next_frame.is_some() {
            return Err(ErrorKind::WouldBlock.into());
        }
        let target = if enabled {
            if self.y900_render == Target::Restoring {
                return Err(ErrorKind::WouldBlock.into());
            }
            let (fb, format) = self
                .idle_composited_primary()
                .ok_or_else(|| Error::other("prepare a single native composited primary first"))?;
            if !compatible(format, format)
                || self.format() != format.code
                || std::fs::read_to_string("/etc/tb522fu/board")?.trim() != "lenovo-tb522fu"
                || !std::fs::read("/sys/firmware/devicetree/base/compatible")?
                    .split(|b| *b == 0)
                    .any(|id| id == b"lenovo,y900")
                || std::fs::read_to_string("/sys/module/msm/parameters/y900_test_only_safe")?.trim() != "Y"
                || std::fs::read_to_string("/sys/module/msm/parameters/y900_dfps_fault")?.trim() != "N"
            {
                return Err(Error::other("unsupported Y900 board, kernel or primary format"));
            }
            y900_half::live_route(&self.surface, fb, FULL)?;
            y900_half::checks()?;
            Target::Half
        } else if self.y900_half_presented() && !self.reset_pending && !self.surface.commit_pending() {
            Target::Restoring
        } else {
            Target::Native
        };
        self.y900_resize(target);
        Ok(())
    }

    pub(super) fn y900_reset_target(&mut self) {
        if self.y900_render != Target::Native {
            // Never submit a stale, already prepared frame from an old VT.
            self.next_frame = None;
            self.y900_resize(Target::Native);
        }
    }

    fn y900_resize(&mut self, target: Target) {
        let (w, h) = target.size();
        self.swapchain.resize(w as u32, h as u32);
        self.primary_plane_element_id = Id::new();
        self.primary_plane_damage_bag = DamageBag::new(4);
        self.damage_tracker = OutputDamageTracker::from_mode_source(self.output_mode_source.clone());
        self.previous_element_states.clear();
        self.element_states.clear();
        self.y900_render = target;
    }

    pub(super) fn y900_render_primary<'a, R, E>(
        &mut self,
        renderer: &mut R,
        elements: &'a [E],
        clear: Color32F,
        mut dmabuf: Dmabuf,
        mut frame: CompositorFrameState<A, F>,
    ) -> Result<RenderFrameResult<'a, A::Buffer, F::Framebuffer, E>, RenderFrameErrorType<A, F, R>>
    where
        E: RenderElement<R>,
        R: Renderer + Bind<Dmabuf>,
        R::TextureId: Texture + 'static,
    {
        let target = self.y900_render;
        let primary = self.surface.plane();
        let (size, scale, transform) = (&self.output_mode_source)
            .try_into()
            .map_err(OutputDamageTrackerError::OutputNoMode)?;
        let (_, current) = self.idle_composited_primary().ok_or(FrameError::EmptyFrame)?;
        let new = frame
            .plane_buffer(primary)
            .ok_or(FrameError::NoFramebuffer)?
            .format();
        if size != Size::from(FULL)
            || dmabuf.size() != Size::from(target.size())
            || dmabuf.y_inverted()
            || !compatible(current, new)
            || dmabuf.format() != new
            || self.surface.current_mode().vrefresh() != 120
            || self.surface.commit_pending()
            || self.surface.vrr_enabled()
            || self.surface.current_color_state().hdr_metadata.is_some()
        {
            return Err(FrameError::NoSupportedPlaneFormat.into());
        }
        // The kernel increments this only for native -> half, after
        // checking the split, VIG assignments and scaler capabilities.
        let entering = target == Target::Half && !self.y900_half_presented();
        let before = if entering {
            Some(y900_half::checks().map_err(|_| FrameError::NoSupportedPlaneFormat)?)
        } else {
            None
        };
        self.surface
            .test_state(
                frame.build_planes(&self.surface, self.supports_fencing, true),
                false,
            )
            .map_err(FrameError::DrmError)?;
        if let Some(before) = before {
            if !y900_half::checks().is_ok_and(|after| after > before) {
                return Err(FrameError::NoSupportedPlaneFormat.into());
            }
        }

        // Age zero invalidates the whole target, including both axes on
        // rotation. Never apply destination-space clips to a smaller FB.
        let mut framebuffer = renderer
            .bind(&mut dmabuf)
            .map_err(|e| RenderFrameError::RenderFrame(OutputDamageTrackerError::Rendering(e)))?;
        if framebuffer.size() != Size::from(target.size()) {
            return Err(FrameError::NoFramebuffer.into());
        }
        let mut tracker = OutputDamageTracker::new(target.size(), scale, transform);
        let scene = target.scene(elements);
        let result = tracker.render_output(renderer, &mut framebuffer, 0, &scene, clear)?;
        let full = Rectangle::from_size(transform.invert().transform_size(target.size().into()));
        if result.damage.map(Vec::as_slice) != Some(&[full][..]) {
            return Err(FrameError::EmptyFrame.into());
        }
        let config = frame.plane_state_mut(primary).unwrap().config.as_mut().unwrap();
        config.sync = Some((result.sync.clone(), None));
        self.primary_plane_damage_bag
            .add(std::iter::once(Rectangle::from_size(target.size().into())));
        let output = RenderFrameResult {
            is_empty: false,
            primary_element: PrimaryPlaneElement::Swapchain(PrimarySwapchainElement {
                slot: config.buffer.clone(),
                transform: transform.invert(),
                damage: self.primary_plane_damage_bag.snapshot(),
                sync: result.sync,
            }),
            overlay_elements: Vec::new(),
            cursor_element: None,
            states: result.states,
            primary_plane_element_id: self.primary_plane_element_id.clone(),
            supports_fencing: self.supports_fencing,
        };
        self.next_frame = Some(PreparedFrame {
            kind: PreparedFrameKind::Partial,
            frame,
        });
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::renderer::element::solid::{SolidColorBuffer, SolidColorRenderElement};

    #[test]
    fn requires_same_explicit_ar24_for_both_swapchains() {
        let ar24 = DrmFormat {
            code: DrmFourcc::Argb8888,
            modifier: DrmModifier::Linear,
        };
        let implicit = DrmFormat {
            modifier: DrmModifier::Invalid,
            ..ar24
        };
        assert!(compatible(ar24, ar24));
        assert!(!compatible(implicit, implicit));
        assert!(!compatible(ar24, implicit));
        for code in [
            DrmFourcc::Xrgb8888,
            DrmFourcc::Argb2101010,
            DrmFourcc::Abgr16161616f,
        ] {
            let other = DrmFormat { code, ..ar24 };
            assert!(!compatible(other, other));
            assert!(!compatible(ar24, other));
        }
    }

    #[test]
    fn every_orientation_covers_the_whole_target_on_entry_motion_and_restore() {
        let scale = Scale::from(2.5);
        let cursor = SolidColorBuffer::new((16, 16), [1., 1., 1., 1.]);
        for transform in [
            Transform::Normal,
            Transform::_90,
            Transform::_180,
            Transform::_270,
        ] {
            let native = transform
                .invert()
                .transform_size(Size::<i32, Physical>::from(FULL));
            let desktop = SolidColorBuffer::new(native.to_logical(2), [0., 0., 0., 1.]);
            for (target, offset) in [(Target::Half, 0), (Target::Half, 20), (Target::Restoring, 40)] {
                let elements = [
                    SolidColorRenderElement::from_buffer(
                        &cursor,
                        (native.w - 40 - offset, native.h - 40),
                        scale,
                        1.,
                        Kind::Cursor,
                    ),
                    SolidColorRenderElement::from_buffer(&desktop, (0, 0), 2., 1., Kind::ScanoutCandidate),
                ];
                let scene = target.scene(&elements);
                let full = Rectangle::from_size(transform.invert().transform_size(target.size().into()));
                let divisor = if target == Target::Half { 2 } else { 1 };
                assert_eq!(scene[0].id(), elements[0].id());
                assert_eq!(scene[0].geometry(scale).loc.x, (native.w - 40 - offset) / divisor);
                assert_eq!(scene[1].geometry(scale), full);
                assert_eq!(scene[1].src(), elements[1].src());
                let mut tracker = OutputDamageTracker::new(target.size(), scale, transform);
                let (damage, states) = tracker.damage_output(0, &scene).unwrap();
                assert_eq!(damage.unwrap().as_slice(), &[full]);
                assert_eq!(
                    states.states[scene[0].id()].visible_area,
                    (40 / divisor).pow(2) as usize
                );
                assert!(states.states[scene[1].id()].visible_area > 0);
            }
        }
    }
}
