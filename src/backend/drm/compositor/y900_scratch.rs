use std::io::{self, Error, ErrorKind};

use crate::backend::renderer::element::utils::RescaleRenderElement;

use super::{
    AsDmabuf, Bind, Buffer, BufferCoords, Color32F, Dmabuf, DrmFormat, DrmFourcc, DrmModifier, Element,
    GbmBuffer, OutputDamageTracker, Physical, Rectangle, RenderElement, Renderer, Size, Texture, Transform,
};

const TARGET: (i32, i32) = (1920, 1280);

fn validate(
    size: Size<i32, BufferCoords>,
    format: DrmFormat,
    scale: f64,
    transform: Transform,
) -> io::Result<()> {
    if size != TARGET.into()
        || format.code != DrmFourcc::Argb8888
        || format.modifier == DrmModifier::Invalid
        || !scale.is_finite()
        || scale <= 0.
        || !(transform == Transform::Normal
            || (transform == Transform::_90
                && std::env::var("NIRI_Y900_PORTRAIT").as_deref() == Ok("90")
                && std::env::var_os("NIRI_Y900_STATIC_POWER").is_none()))
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "unsupported Y900 scratch target",
        ));
    }
    Ok(())
}

fn half_scene<E: Element>(elements: &[E]) -> Vec<RescaleRenderElement<&E>> {
    elements
        .iter()
        .map(|e| RescaleRenderElement::from_element(e, (0, 0).into(), 0.5))
        .collect()
}

/// Composite a privacy-filtered native Y900 scene into the caller's fresh scratch BO.
///
/// Only for the explicit single-output 3840 × 2560 TEST_ONLY experiment. Pass the
/// original output scale, front-to-back elements with protected content excluded,
/// and a dedicated BO that has never been queued or displayed. The caller owns
/// the one-shot guard and may register this same BO as a framebuffer on success.
/// No live swapchain, scanout plane, capture buffer or output state is touched.
pub fn y900_render_scratch<R, E>(
    renderer: &mut R,
    bo: &GbmBuffer,
    scale: f64,
    transform: Transform,
    elements: &[E],
) -> io::Result<()>
where
    R: Renderer + Bind<Dmabuf>,
    E: RenderElement<R>,
{
    validate(bo.size(), bo.format(), scale, transform)?;
    if elements.is_empty() {
        return Err(Error::new(ErrorKind::InvalidInput, "empty Y900 scene"));
    }
    let mut dmabuf = bo.export().map_err(Error::other)?;
    if dmabuf.size() != bo.size() || dmabuf.format() != bo.format() || dmabuf.y_inverted() {
        return Err(Error::other("unexpected Y900 dma-buf layout"));
    }
    let mut fb = renderer
        .bind(&mut dmabuf)
        .map_err(|err| Error::other(format!("Y900 scratch bind: {err}")))?;
    if fb.size() != bo.size() {
        return Err(Error::other("unexpected Y900 renderer target size"));
    }

    // A fresh tracker at age zero covers the whole BO. No direct scanout,
    // cursor/overlay assignment or destination-space KMS damage clips.
    let scene = half_scene(elements);
    let mut tracker = OutputDamageTracker::new(TARGET, scale, transform);
    let result = tracker
        .render_output(renderer, &mut fb, 0, &scene, Color32F::TRANSPARENT)
        .map_err(|err| Error::other(format!("Y900 scratch render: {err}")))?;
    result.sync.wait().map_err(Error::other)?;
    let full = Rectangle::<i32, Physical>::from_size(transform.invert().transform_size(TARGET.into()));
    if result.damage.map(Vec::as_slice) != Some(&[full][..])
        || !result.states.states.values().any(|state| state.visible_area > 0)
    {
        return Err(Error::other("incomplete Y900 scratch composition"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::renderer::element::{Kind, solid::SolidColorBuffer, solid::SolidColorRenderElement};

    #[test]
    fn refuses_native_bo_implicit_modifier_rotation_and_invalid_scale() {
        let mut format = DrmFormat {
            code: DrmFourcc::Argb8888,
            modifier: DrmModifier::Linear,
        };
        let size = TARGET.into();
        let normal = Transform::Normal;
        assert!(validate(size, format, 2.5, normal).is_ok());
        assert!(validate((3840, 2560).into(), format, 2.5, normal).is_err());
        assert!(validate(size, format, 2.5, Transform::_90).is_err());
        for scale in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(validate(size, format, scale, normal).is_err());
        }
        format.code = DrmFourcc::Xrgb8888;
        assert!(validate(size, format, 2.5, normal).is_err());
        format.code = DrmFourcc::Argb8888;
        format.modifier = DrmModifier::Invalid;
        assert!(validate(size, format, 2.5, normal).is_err());
    }

    #[test]
    fn composes_cursor_and_scanout_candidate_in_one_fully_damaged_target() {
        let cursor = SolidColorBuffer::new((16, 16), [1., 1., 1., 1.]);
        let desktop = SolidColorBuffer::new((1536, 1024), [0., 0., 0., 1.]);
        let elements = [
            SolidColorRenderElement::from_buffer(&cursor, (3800, 2520), 2.5, 1., Kind::Cursor),
            SolidColorRenderElement::from_buffer(&desktop, (0, 0), 2.5, 1., Kind::ScanoutCandidate),
        ];
        let scene = half_scene(&elements);
        let scale = 2.5.into();
        let full = Rectangle::<i32, Physical>::from_size(TARGET.into());
        assert_eq!(
            scene[0].geometry(scale),
            Rectangle::new((1900, 1260).into(), (20, 20).into())
        );
        assert_eq!(scene[1].geometry(scale), full);
        assert_eq!(scene[1].src(), elements[1].src());
        let mut tracker = OutputDamageTracker::new(TARGET, scale, Transform::Normal);
        let (damage, states) = tracker.damage_output(0, &scene).unwrap();
        assert_eq!(damage.unwrap().as_slice(), &[full]);
        assert_eq!(states.states[scene[0].id()].visible_area, 400);
        assert_eq!(states.states[scene[1].id()].visible_area, 1920 * 1280 - 400);
    }
}
