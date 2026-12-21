use bevy::prelude::*;
use bevy::render::render_resource::ShaderType;

use crate::gi::constants::GI_SCREEN_PROBE_SIZE;
use crate::gi::types::OmniLightSource2D;

#[rustfmt::skip]
#[derive(Default, Clone, ShaderType)]
pub struct GpuOmniLightSource {
    pub center:         Vec2,
    pub intensity:      f32,
    pub color:          Vec3,
    /// The distance at which the light is gone.
    pub reach:          f32,
    /// The light's curve ([`OmniLightSource2D::curve`]): the share of its
    /// brightness kept at `x` of the reach is
    /// `(1 - x^power)² / (1 + tail * x²)`.
    pub power:          f32,
    pub tail:           f32,
    /// Normalized cone axis (spotlight direction).
    pub cone_dir:       Vec2,
    /// Cosine of the cone half-angle (outer rim). `cos(PI) = -1` for a full
    /// circle, so the cone test passes everywhere by default.
    pub cone_cos:       f32,
    /// Cosine of the inner edge (`half_angle - softness`); the cone fades from
    /// full at `cone_cos_inner` to zero at `cone_cos`.
    pub cone_cos_inner: f32,
    /// Near-field fade radius in world units (0 = off).
    pub cone_near_fade: f32,
}

impl GpuOmniLightSource
{
    pub fn new(light: OmniLightSource2D, center: Vec2) -> Self
    {
        // The light math is linear, so the color goes in as linear light.
        let color = light.color.to_linear();
        let cone_dir = light.cone_direction.try_normalize().unwrap_or(Vec2::X);
        let half_angle = light.cone_half_angle.clamp(0.0, core::f32::consts::PI);
        let inner = (half_angle - light.cone_softness.max(0.0)).max(0.0);
        let (power, tail) = light.curve();
        Self {
            center,
            intensity: light.intensity,
            color: color.to_vec3(),
            reach: light.reach.max(0.0),
            power,
            tail,
            cone_dir,
            // Larger angle → smaller cosine, so the outer rim has the smaller
            // value and cone_cos_inner >= cone_cos.
            cone_cos: half_angle.cos(),
            cone_cos_inner: inner.cos(),
            cone_near_fade: light.cone_near_fade.max(0.0),
        }
    }
}

#[rustfmt::skip]
#[derive(Default, Clone, ShaderType)]
pub struct GpuLightSourceBuffer {
    pub count: u32,
    #[shader(size(runtime))]
    pub data:  Vec<GpuOmniLightSource>,
}

#[rustfmt::skip]
#[derive(Default, Clone, ShaderType)]
pub struct GpuLightOccluder2D {
    pub center: Vec2,
    pub rotation: Vec4,
    pub h_extent: Vec2,
    pub radius: f32,
    pub kind: u32,
    pub params_a: Vec4,
    pub params_b: Vec4,
    pub lit_depth: f32,
    pub lit_floor: f32,
    pub lit_through: f32,
    pub face: f32,
    /// `OccluderPart::gpu`.
    pub part: u32,
    /// A fill's outline stretches and their reach (`outline_lists`).
    pub list_start: u32,
    pub list_len: u32,
    pub list_reach: f32,
}

#[rustfmt::skip]
#[derive(Default, Clone, ShaderType)]
pub struct GpuLightOccluderBuffer {
    pub count: u32,
    #[shader(size(runtime))]
    pub data:  Vec<GpuLightOccluder2D>,
}

#[rustfmt::skip]
#[derive(Default, Clone, ShaderType)]
pub struct GpuCameraParams {
    pub screen_size:       Vec2,
    pub screen_size_inv:   Vec2,
    pub view_proj:         Mat4,
    pub inverse_view_proj: Mat4,
    pub sdf_scale:         Vec2,
    pub inv_sdf_scale:     Vec2,
    /// World units per screen pixel. Allows shaders to scale constants
    /// that were originally tuned for pixel-scale (1 world unit = 1 pixel).
    pub pixel_world_size:  Vec2,
}

#[rustfmt::skip]
#[derive(Clone, ShaderType, Debug)]
pub struct GpuLightPassParams {
    pub frame_counter:          i32,
    pub probe_size:             i32,
    pub probe_atlas_cols:       i32,
    pub probe_atlas_rows:       i32,
    pub skylight_color:         Vec3,

    pub reservoir_size:              u32,
    pub smooth_kernel_size_h:        u32,
    pub smooth_kernel_size_w:        u32,
    pub direct_light_contrib:        f32,
    pub indirect_light_contrib:      f32,
    pub indirect_rays_per_sample:    i32,
    pub indirect_rays_radius_factor: f32,
    pub boundary_cells:              f32,
    pub least_light:                 f32,
}

impl Default for GpuLightPassParams
{
    fn default() -> Self
    {
        Self {
            frame_counter:    0,
            probe_size:       0,
            probe_atlas_cols: 0,
            probe_atlas_rows: 0,
            skylight_color:   Vec3::new(0.003, 0.0078, 0.058) / 100.0,

            reservoir_size:         16,
            smooth_kernel_size_h:   3,
            smooth_kernel_size_w:   3,
            direct_light_contrib:   0.2,
            indirect_light_contrib: 0.8,
            boundary_cells:         1.0,
            least_light:            0.0,

            indirect_rays_per_sample:    64,
            indirect_rays_radius_factor: 3.0,
        }
    }
}

#[rustfmt::skip]
#[derive(Clone, ShaderType, Default)]
pub struct GpuProbeData {
    pub camera_pose: Vec2,
}

#[rustfmt::skip]
#[derive(Clone, ShaderType)]
pub struct GpuProbeDataBuffer {
    pub count: u32,
    #[shader(size(runtime))]
    pub data:  Vec<GpuProbeData>,
}

impl Default for GpuProbeDataBuffer
{
    fn default() -> Self
    {
        const MAX_PROBES: u32 = (GI_SCREEN_PROBE_SIZE * GI_SCREEN_PROBE_SIZE) as u32;
        Self {
            count: MAX_PROBES,
            data:  vec![
                GpuProbeData {
                    camera_pose: Vec2::ZERO,
                };
                MAX_PROBES as usize
            ],
        }
    }
}

#[rustfmt::skip]
#[derive(Clone, ShaderType, Default)]
pub struct GpuSkyShade {
    pub center:   Vec2,
    /// The inverse of the shade's rotation: world to its frame.
    pub rotation: Vec4,
    pub h_extent: Vec2,
    pub radius:   f32,
    /// 0 for the rounded box, else the shape's number in the custom module.
    pub kind:     u32,
    pub params_a: Vec4,
    pub params_b: Vec4,
    pub strength: f32,
    pub fade:     f32,
    /// How many cells its grid has each way (`SkyShadeGrid2D`); none when
    /// it has no grid.
    pub grid_size: UVec2,
    /// Where its grid's corners start in the grid buffer.
    pub grid_at:   u32,
}

#[rustfmt::skip]
#[derive(Clone, ShaderType, Default)]
pub struct GpuSkyShadeBuffer {
    pub count: u32,
    #[shader(size(runtime))]
    pub data: Vec<GpuSkyShade>,
}

/// How far the sky has come to each corner of every shade's grid, one
/// shade's after another's (`SkyShadeGrid2D::walked`), none farther than
/// its shade's fade.
#[rustfmt::skip]
#[derive(Clone, ShaderType, Default)]
pub struct GpuSkyGridBuffer {
    pub count: u32,
    #[shader(size(runtime))]
    pub data: Vec<f32>,
}
