use bevy::prelude::*;

#[rustfmt::skip]
#[derive(Reflect, Component, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
// Visibility brings the Inherited and View visibility the extraction reads,
// and Transform the GlobalTransform: without them a light or an occluder is
// skipped with no warning. No VisibilityClass: nothing draws a light or an
// occluder from a view's visible entities, and a class would put every one
// in them each frame, to be sorted, extracted and diffed for nothing.
#[require(Visibility, Transform)]
#[reflect(Component, Default)]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct OmniLightSource2D {
    /// Linear light at the lamp: 1.0 shows a sprite as drawn, 2.0 twice as
    /// bright. Past 1.0 a white sprite clips to white.
    pub intensity:          f32,
    pub color:              Color,
    /// The distance, in world units, at which the light is gone. Nothing
    /// past it is lit and no probe past it marches toward the lamp, so a
    /// short reach is also a cheap light.
    pub reach:              f32,
    /// The distance at which the light is at half its `intensity`: the
    /// shape of the light between the lamp and its `reach`. Near the lamp
    /// it is a hot center with a long tail, near the middle a soft pool,
    /// near the reach a flat pool with a hard edge ([`LightShape`] names
    /// the three). Held between 0.5% and 98% of the reach.
    pub half_at:            f32,
    pub jitter_intensity:   f32,
    pub jitter_translation: f32,
    /// Cone (spotlight) shaping. The light only illuminates within a cone of
    /// half-angle `cone_half_angle` around `cone_direction`. The default is a
    /// full circle (`cone_half_angle = PI`), so an unconfigured light is a
    /// plain omnidirectional point light and every existing call site is
    /// unaffected. `cone_direction` need not be normalized; the shader
    /// normalizes it. A soft edge fades over `cone_softness` radians inside the
    /// rim. See cargo-space ADR 0003.
    ///
    /// The cone fields are `#[reflect(default)]` so scenes serialized before
    /// they existed still deserialize — a missing `cone_half_angle` fills with
    /// PI (full circle) via [`default_cone_half_angle`], the others with their
    /// zero value (harmless once the half-angle is full-circle).
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub cone_direction:     Vec2,
    #[reflect(default = "default_cone_half_angle")]
    #[cfg_attr(feature = "serde", serde(default = "default_cone_half_angle"))]
    pub cone_half_angle:    f32,
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub cone_softness:      f32,
    /// Near-field fade radius in world units. The light ramps from 0 at its
    /// center up to full over this distance, muting the jagged region near the
    /// cone apex where each probe spans a large angle. `0` (default) disables it.
    /// Fixed physical size (independent of camera zoom).
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub cone_near_fade:     f32,
}

/// Default `cone_half_angle`: a full circle, so an unconfigured or pre-cone
/// light is a plain omnidirectional point light.
pub fn default_cone_half_angle() -> f32
{
    core::f32::consts::PI
}

#[rustfmt::skip]
#[derive(Reflect, Component, Default, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
// Visibility brings the Inherited and View visibility the extraction reads,
// and Transform the GlobalTransform: without them a light or an occluder is
// skipped with no warning. No VisibilityClass: nothing draws a light or an
// occluder from a view's visible entities, and a class would put every one
// in them each frame, to be sorted, extracted and diffed for nothing.
#[require(Visibility, Transform)]
#[reflect(Component)]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct LightOccluder2D {
    /// Half the occluder's bounding box.
    pub h_size: Vec2,
    /// How far its corners are rounded, 0 for a box. Every shape the SDF
    /// pass draws is a rounded box: a circle is a square rounded by half
    /// its side, a capsule a box rounded by half its width, and a shape
    /// shrunk by a margin keeps its outline when the radius shrinks by the
    /// same margin. Absent from a file saved before it existed: 0.
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub radius: f32,
    /// A shape of the app's own instead of the rounded box: a WESL shader
    /// with `fn sdf(p: vec2<f32>, a: vec4<f32>, b: vec4<f32>) -> f32`, the
    /// signed distance at `p` meters from the center in the occluder's
    /// frame, `params` as `a` and `b`. Exact inside a disc of `h_size.x`
    /// and the disc's own distance outside it, which is a lower bound the
    /// march can step by; `radius` is then an inset, how far inside the
    /// shape the shadow starts. Not saved: presentation gives it
    /// (`gi::custom_sdf`).
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(skip))]
    pub sdf: Option<Handle<Shader>>,
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub params: [f32; 8],
    /// How far light reaches into the occluder from its surface, meters. A
    /// probe inside is lit as the nearest surface is, faded by
    /// `exp(-depth / lit_depth)` and never below `lit_floor`. At 0 the
    /// interior gets the skylight alone, a cave: a wall's default.
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub lit_depth: f32,
    /// The least share of the surface's light the interior gets, 0 to 1.
    /// 1 lights the whole interior as its surface: a solid, whose shadow
    /// falls only on what is behind it.
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub lit_floor: f32,
    /// Which way a lamp's light reaches a point inside: false, from the
    /// nearest point of the surface, lit or not, so the side away from the
    /// lamp copies its shadowed surface; true, through the occluder toward
    /// each lamp, faded by the distance it crosses, so a far side fades
    /// instead. Only an interior with depth or floor above 0 is lit at all.
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub lit_through: bool,
    /// How far its drawing reaches outside it, in world units: the strip
    /// of the drawing that is its lit face, for an occluder made smaller
    /// than what it stands for so that the face catches the light. The
    /// irradiance filter keeps the light inside an occluder out of the open
    /// beside it; a pixel on this strip is still blended with the inside,
    /// as the rest of the drawing is, or the strip would be a line of the
    /// open's light along it. 0 for an occluder as big as its drawing.
    /// Absent from a file saved before it existed: 0.
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub face: f32,
    /// What the occluder is to its shape: a shape of its own, or a part of
    /// one built of many (`OccluderPart`). Absent from a file saved before
    /// it existed: a shape of its own.
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub part: OccluderPart,
}

/// What an occluder is to the shape it belongs to.
///
/// A shape built of many boxes side by side, a tilemap's rock, reads zero
/// along every seam between two of them inside it: each box measures to its
/// own edges, and a seam is an edge of two. Inside, the seams are then
/// surfaces, and an interior lit as its nearest surface is lit as a seam.
/// Such a shape gives its boxes as [`OccluderPart::Fill`] and its outline
/// as [`OccluderPart::Outline`] stretches. Outside, its distance is the
/// fills', exact there; inside, the nearest stretch's, which has no seams.
/// The outline is measured only as deep as the shape's light shows
/// (`lit_depth`, to a fade of 1/256), or at any depth when it has a
/// `lit_floor` or is `lit_through`; deeper, the shape reads as far inside.
#[derive(Reflect, Default, Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[reflect(Default)]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub enum OccluderPart
{
    /// A shape of its own, inside and out.
    #[default]
    Whole,
    /// One of a shape's boxes: the shape's distance outside, and where it
    /// is inside.
    Fill,
    /// A stretch of a shape's outline: a box of no thickness, `h_size`
    /// zero across it, giving the shape's depth inside. Its lit values are
    /// the shape's.
    Outline,
}

impl OccluderPart
{
    /// The number the SDF pass knows it by (`gi_sdf.wesl`).
    pub(crate) fn gpu(self) -> u32
    {
        match self {
            Self::Whole => 0,
            Self::Fill => 1,
            Self::Outline => 2,
        }
    }
}

/// The named shapes of a light between its lamp and its reach: where
/// [`OmniLightSource2D::half_at`] lies, as a share of the reach.
#[derive(Reflect, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightShape
{
    /// Half at 45% of the reach: bright in the middle, fading evenly to
    /// nothing. A room's lamp.
    SoftPool,
    /// Half at 80% of the reach: nearly even inside, then a quick edge. A
    /// screen's glow on what stands at it, a spot on a floor.
    HardPool,
    /// Half at 10% of the reach: a hot center and a long, faint tail. A
    /// searchlight, a spark.
    LongThrow,
}

impl LightShape
{
    /// Where the light is at half, as a share of its reach.
    pub const fn half_share(self) -> f32
    {
        match self {
            Self::SoftPool => 0.45,
            Self::HardPool => 0.8,
            Self::LongThrow => 0.1,
        }
    }
}

/// How much of its tuned `intensity` an [`OmniLightSource2D`] on the same
/// entity gives now, from 0 (dark) to 1 (as tuned): a dimmer a game turns
/// each frame, a lamp dipping, with what is tuned left alone. A light without
/// one gives all of it. Not serialized: what turns it sets it again.
#[derive(Reflect, Component, Clone, Copy, Debug, PartialEq)]
#[reflect(Component, Default)]
pub struct LightDimmer(pub f32);

impl Default for LightDimmer
{
    fn default() -> Self
    {
        Self(1.0)
    }
}

/// The half share at which the two halves of the curve meet: where the
/// plain rim `(1 - x²)²` is itself at half.
const PLAIN_HALF: f32 = 0.541_196_1;

impl OmniLightSource2D
{
    /// The least and the greatest share of its reach a light's half may lie
    /// at: the range of the curve. A half outside it is read as the nearer
    /// end.
    pub const HALF_SHARE: (f32, f32) = (0.005, 0.98);

    /// This light with `reach` and the named `shape`.
    pub fn shaped(self, reach: f32, shape: LightShape) -> Self
    {
        Self {
            reach,
            half_at: shape.half_share() * reach,
            ..self
        }
    }

    /// The two numbers of the light's curve, as the probe shader takes
    /// them (`light_falloff` in `gi_attenuation.wesl`): the share of its
    /// brightness a light keeps at `x` of its reach is
    /// `(1 - x^power)² / (1 + tail * x²)`.
    ///
    /// The rim `(1 - x^power)²` brings every light to nothing at its reach
    /// with no edge. With the half nearer the lamp than the plain rim puts
    /// it, the power stays 2 and the tail pulls the middle down: an
    /// inverse-square light, cut off. With the half farther out, there is
    /// no tail and a higher power flattens the pool and steepens its edge.
    pub fn curve(&self) -> (f32, f32)
    {
        let share = if self.reach > 0.0 {
            (self.half_at / self.reach).clamp(Self::HALF_SHARE.0, Self::HALF_SHARE.1)
        } else {
            PLAIN_HALF
        };
        if share <= PLAIN_HALF {
            let rim = (1.0 - share * share).powi(2);
            (2.0, ((2.0 * rim - 1.0) / (share * share)).max(0.0))
        } else {
            (
                (1.0 - core::f32::consts::FRAC_1_SQRT_2).ln() / share.ln(),
                0.0,
            )
        }
    }

    /// How bright the light is `distance` from the lamp, unshadowed and
    /// inside its cone: what the probe shader computes, for a test, a
    /// drawing of the curve, or a judgment made without the game running.
    pub fn brightness_at(&self, distance: f32) -> f32
    {
        if self.reach <= 0.0 || distance >= self.reach {
            return 0.0;
        }
        let (power, tail) = self.curve();
        let x = (distance / self.reach).max(0.0);
        let rim = 1.0 - x.powf(power);
        self.intensity * rim * rim / (1.0 + tail * x * x)
    }
}

impl Default for OmniLightSource2D
{
    fn default() -> Self
    {
        Self {
            intensity:          0.0,
            color:              Color::default(),
            // A soft pool: a light given only a brightness and a color
            // shows.
            reach:              4.0,
            half_at:            LightShape::SoftPool.half_share() * 4.0,
            jitter_intensity:   0.0,
            jitter_translation: 0.0,
            // Full-circle cone: an unconfigured light is a plain omni point
            // light, so every existing call site and serialized scene is
            // unaffected.
            cone_direction:     Vec2::X,
            cone_half_angle:    core::f32::consts::PI,
            cone_softness:      0.0,
            cone_near_fade:     0.0,
        }
    }
}

impl From<(f32, f32)> for LightOccluder2D
{
    fn from(value: (f32, f32)) -> Self
    {
        LightOccluder2D {
            h_size: value.into(),
            ..default()
        }
    }
}

impl From<Vec2> for LightOccluder2D
{
    fn from(value: Vec2) -> Self
    {
        LightOccluder2D {
            h_size: value,
            ..default()
        }
    }
}

/// An area that takes a share of the skylight away, and only the skylight:
/// lights inside are as bright as anywhere. The share is `strength` deep
/// inside, fading in from the outline over `fade`, so its edge is a dusk
/// and not a line. Where shades overlap, the strongest counts. Each probe
/// is shaded by where it is, not by where the camera is.
///
/// Its shape is an occluder's: a rounded box, or the app's own shape when
/// `sdf` names one (`gi::custom_sdf`), the same shader an occluder can draw.
/// With a [`SkyShadeGrid2D`] beside it, the box is cut in cells and the
/// depth is how far the sky has come, given corner by corner.
/// Skipped while hidden, and while [`BevyMagicLight2DSettings::shade_sky`]
/// is off.
///
/// [`BevyMagicLight2DSettings::shade_sky`]: crate::prelude::BevyMagicLight2DSettings::shade_sky
#[rustfmt::skip]
#[derive(Reflect, Component, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
// Visibility brings the Inherited visibility the extraction reads, and
// Transform the GlobalTransform.
#[require(Visibility, Transform)]
#[reflect(Component, Default)]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct SkyShade2D {
    /// Half the box. With an `sdf`, `h_size.x` is the radius of the disc
    /// the shape lies in: nothing outside it is shaded.
    pub h_size:   Vec2,
    /// How far the box's corners are rounded, 0 for a box.
    #[cfg_attr(feature = "serde", serde(default))]
    pub radius:   f32,
    /// A shape of the app's own instead of the box, as
    /// [`LightOccluder2D::sdf`]: the signed distance at `p` meters from the
    /// center in the shade's frame, `params` as `a` and `b`. Not saved.
    #[reflect(default)]
    #[cfg_attr(feature = "serde", serde(skip))]
    pub sdf:      Option<Handle<Shader>>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub params:   [f32; 8],
    /// The share of the skylight taken away deep inside, 0 to 1.
    pub strength: f32,
    /// How far in from the outline the shade reaches its strength, meters.
    /// Most of the dark comes early: a third of the way in, over 60 % of
    /// the strength is there. 0 is a hard edge.
    pub fade:     f32,
}

impl Default for SkyShade2D
{
    fn default() -> Self
    {
        Self {
            h_size:   Vec2::ONE,
            radius:   0.0,
            sdf:      None,
            params:   [0.0; 8],
            strength: 1.0,
            fade:     0.0,
        }
    }
}

/// On a [`SkyShade2D`]: how far the sky has come to reach every corner of
/// a grid of cells laid over its box, in place of the depth from its
/// outline. For a place whose dark is worked out by the app: a hull, lit by
/// the sky only where it is open, and less the farther in.
///
/// `size.x` by `size.y` cells fill the shade's box (`h_size`), and `walked`
/// has a distance in world units for each of their `(size.x + 1) *
/// (size.y + 1)` corners, in rows from the bottom left: 0 where the sky is
/// whole, infinite where it never gets. At a corner the shade takes its
/// `strength` by that distance as it does by depth: none at 0, all of it
/// at `fade` and beyond. Inside a cell the share goes smoothly between its
/// four corners', so a cell with sky on one side and none on the other, a
/// wall's, goes evenly from lit on its one face to dark on the other. The shade's `radius` is not read. A
/// grid whose `walked` is not that long shades nothing.
#[derive(Reflect, Component, Clone, Debug, Default, PartialEq)]
#[reflect(Component, Default)]
pub struct SkyShadeGrid2D
{
    pub size:   UVec2,
    pub walked: Vec<f32>,
}

impl SkyShadeGrid2D
{
    /// Whether the grid has a distance for every corner of its cells.
    pub fn is_whole(&self) -> bool
    {
        self.size.x > 0
            && self.size.y > 0
            && self.walked.len() == ((self.size.x + 1) * (self.size.y + 1)) as usize
    }
}

#[rustfmt::skip]
#[derive(Reflect, Component, Clone, Copy, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[reflect(Component)]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct SkylightLight2D {
    pub color:     Color,
    /// Linear light everywhere the sky reaches, in the unit of
    /// [`OmniLightSource2D::intensity`].
    pub intensity: f32,
}

#[cfg(test)]
mod tests
{
    use super::*;

    fn light(reach: f32, half_at: f32) -> OmniLightSource2D
    {
        OmniLightSource2D {
            intensity: 2.0,
            reach,
            half_at,
            ..default()
        }
    }

    /// At the lamp a light is its intensity, at `half_at` half of it, and at
    /// its reach nothing: for a hot center, a soft pool and a hard edge.
    #[test]
    fn a_light_is_whole_at_the_lamp_half_at_its_half_and_gone_at_its_reach()
    {
        for share in [0.005, 0.02, 0.1, 0.3, 0.45, 0.54, 0.55, 0.8, 0.98] {
            let light = light(8.0, share * 8.0);
            assert!(
                (light.brightness_at(0.0) - 2.0).abs() < 1e-5,
                "{share}: at the lamp"
            );
            let half = light.brightness_at(light.half_at);
            assert!((half - 1.0).abs() < 1e-3, "{share}: {half} at its half");
            assert_eq!(light.brightness_at(8.0), 0.0, "{share}: at its reach");
            assert_eq!(light.brightness_at(9.0), 0.0, "{share}: past its reach");
        }
    }

    /// Farther from the lamp is never brighter.
    #[test]
    fn a_light_only_fades_with_distance()
    {
        for share in [0.005, 0.1, 0.45, 0.8, 0.98] {
            let light = light(5.0, share * 5.0);
            let mut last = f32::INFINITY;
            for step in 0..=500 {
                let now = light.brightness_at(step as f32 * 0.01);
                assert!(now <= last + 1e-6, "{share}: brighter at step {step}");
                last = now;
            }
        }
    }

    /// The two halves of the curve meet: a half just under and just over
    /// the plain rim's give the same light.
    #[test]
    fn the_curve_has_no_step_where_its_halves_meet()
    {
        let under = light(1.0, PLAIN_HALF - 1e-4);
        let over = light(1.0, PLAIN_HALF + 1e-4);
        for step in 0..=100 {
            let d = step as f32 * 0.01;
            assert!(
                (under.brightness_at(d) - over.brightness_at(d)).abs() < 2e-3,
                "at {d}"
            );
        }
    }

    /// A half outside the reach, or a reach of nothing, is held to a curve
    /// with no NaN in it.
    #[test]
    fn a_half_out_of_range_is_held_inside_the_reach()
    {
        for (reach, half_at) in [(4.0, 0.0), (4.0, 9.0), (4.0, -1.0), (0.0, 1.0)] {
            let light = light(reach, half_at);
            let (power, tail) = light.curve();
            assert!(power.is_finite() && power > 0.0 && tail.is_finite() && tail >= 0.0);
            assert!(light.brightness_at(reach * 0.5).is_finite());
        }
    }

    #[test]
    fn a_grid_is_whole_with_a_distance_for_every_corner()
    {
        let grid = |size: UVec2, corners: usize| SkyShadeGrid2D {
            size,
            walked: vec![0.0; corners],
        };
        assert!(grid(UVec2::new(3, 2), 12).is_whole());
        assert!(!grid(UVec2::new(3, 2), 6).is_whole());
        assert!(!grid(UVec2::ZERO, 1).is_whole());
    }

    #[test]
    fn a_named_shape_puts_the_half_at_its_share_of_the_reach()
    {
        let lamp = OmniLightSource2D::default().shaped(10.0, LightShape::HardPool);
        assert_eq!((lamp.reach, lamp.half_at), (10.0, 8.0));
    }
}
