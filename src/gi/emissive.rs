//! Emissive: a thing in the lit world that gives off light of its own, so
//! it shows as drawn whatever light falls on it. A proof.
//!
//! The composite multiplies every pixel of the floor picture by the light
//! there. An emissive thing is drawn into that picture like anything else,
//! in its place in the order, and its shader divides its color by the same
//! light first: the composite's multiply then gives back what was drawn.
//! Because it stays in the floor picture, whatever is drawn in front of it
//! covers it, and a soft edge blends with what is behind as any edge does.
//!
//! It holds because the light pass runs before the cameras each frame, so
//! the light the shader reads is the light the composite multiplies by, and
//! because the floor picture has no ceiling at white.

use bevy::prelude::*;
use bevy::reflect::TypePath;
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;
use bevy::sprite_render::{AlphaMode2d, Material2d};

use crate::gi::pipeline::GiTargetsWrapper;

/// The least light the floor is lit by, and the least an emissive thing
/// divides by: both sides use it, so they cancel where there is no light at
/// all. A sixteen-bit picture holds a glow of 15 divided by it.
pub const EMISSIVE_LIGHT_FLOOR: f32 = 1.0 / 4096.0;

/// A rectangle that glows by itself: on a `Mesh2d`, drawn by the camera
/// that draws the floor picture.
#[rustfmt::skip]
#[derive(AsBindGroup, Clone, TypePath, Asset)]
pub struct EmissiveMaterial {
    /// What it shows, linear, where 1.0 is white and more blooms; and how
    /// much of what is behind it it covers.
    #[uniform(0)]
    pub glow:  Vec4,
    /// x: 0 is a rectangle with a hard edge, 1 a round glow that fades out
    /// from its middle.
    #[uniform(0)]
    pub shape: Vec4,
    /// The light picture. `None` until
    /// [`system_point_emissives_at_the_light`] has set it.
    #[texture(1)]
    #[sampler(2)]
    light:     Option<Handle<Image>>,
}

impl EmissiveMaterial
{
    pub fn new(glow: LinearRgba, soft: f32) -> Self
    {
        Self {
            glow:  glow.to_vec4(),
            shape: Vec4::new(soft.clamp(0.0, 1.0), 0.0, 0.0, 0.0),
            light: None,
        }
    }
}

impl Material2d for EmissiveMaterial
{
    fn fragment_shader() -> ShaderRef
    {
        "embedded://bevy_magic_light_2d/gi/shaders/gi_emissive.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode2d
    {
        AlphaMode2d::Blend
    }
}

/// Keeps every [`EmissiveMaterial`] reading the light picture as it is: a
/// new material has none, and a resize makes the picture anew.
pub fn system_point_emissives_at_the_light(
    targets: Res<GiTargetsWrapper>,
    mut materials: ResMut<Assets<EmissiveMaterial>>,
)
{
    let Some(light) = targets
        .targets
        .as_ref()
        .map(|targets| &targets.ss_filter_target)
    else {
        return;
    };
    let stale: Vec<_> = materials
        .iter()
        .filter(|(_, material)| material.light.as_ref() != Some(light))
        .map(|(id, _)| id)
        .collect();
    for id in stale {
        if let Some(mut material) = materials.get_mut(id) {
            material.light = Some(light.clone());
        }
    }
}
