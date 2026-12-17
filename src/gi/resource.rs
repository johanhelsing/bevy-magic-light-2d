use bevy::prelude::*;
#[cfg(feature = "egui")]
use bevy_inspector_egui::prelude::ReflectInspectorOptions;
#[cfg(feature = "egui")]
use bevy_inspector_egui::InspectorOptions;

use crate::gi::constants::GI_SCREEN_PROBE_SIZE;
use crate::gi::util;

#[derive(Copy, Clone, Reflect)]
pub struct TargetScalingParams
{
    /// Scale factor for SDF map.
    pub sdf_scale:           f32,
    /// Texels of the coarse SDF per window pixel. It covers
    /// `COARSE_SDF_VIEW_SCALE` times the view, so at 0.25 one texel spans 24
    /// window pixels.
    pub coarse_sdf_scale:    f32,
    /// The most rows of pixels the lighting runs at: a window taller than
    /// this lights a copy of itself scaled down to it, its shape kept, and
    /// the composite stretches the light over the window. `None`, or a
    /// window no taller, lights every pixel. The probe grid, the filter and
    /// the targets they write follow it; the SDF follows the window and
    /// `sdf_scale` alone. Fewer rows cost the passes after the SDF less, and
    /// lose detail at a shadow's edge and on a lit face. A view is as tall
    /// in the world on any window, so a cap keeps the light's detail, and
    /// its cost, the same on a larger screen.
    pub lighting_max_height: Option<u32>,
}

impl Default for TargetScalingParams
{
    fn default() -> Self
    {
        Self {
            sdf_scale:           0.5,
            coarse_sdf_scale:    0.25,
            lighting_max_height: None,
        }
    }
}

#[derive(Resource, Copy, Clone, Reflect)]
#[reflect(Resource)]
pub struct BevyMagicLight2DSettings
{
    pub light_pass_params:              LightPassParams,
    pub target_scaling_params:          TargetScalingParams,
    /// Upload each row of equal occluders that touch end to end, a tilemap's
    /// tiles for one, as a single box. The SDF pass costs texels times
    /// occluders on the GPU; the merge costs a sort of the occluders on the
    /// CPU, in frames where any of them changed.
    pub merge_occluder_rows:            bool,
    /// Drop a shape shader from the occluder module once no occluder uses
    /// it, and recompile the SDF pass; off, the module only grows, so a
    /// shape that comes and goes recompiles nothing. On for an app that
    /// generates occluder shaders at runtime and would otherwise grow the
    /// module without bound (`gi::custom_sdf`).
    pub forget_unused_occluder_shaders: bool,
    /// Let each [`SkyShade2D`](crate::prelude::SkyShade2D) take its share
    /// of the skylight. Off, the sky is as strong everywhere: an editor's
    /// view that lights a dark level up.
    pub shade_sky:                      bool,
}

impl Default for BevyMagicLight2DSettings
{
    fn default() -> Self
    {
        Self {
            light_pass_params:              default(),
            target_scaling_params:          default(),
            merge_occluder_rows:            true,
            forget_unused_occluder_shaders: false,
            shade_sky:                      true,
        }
    }
}

#[rustfmt::skip]
#[derive(Reflect, Copy, Clone, Debug)]
#[cfg_attr(feature = "egui", derive(InspectorOptions))]
#[cfg_attr(feature = "egui", reflect(InspectorOptions))]
pub struct LightPassParams {
    /// Number of previous frames to keep in the reservoir.
    #[cfg_attr(feature = "egui", inspector(min = 1, max = 64))]
    pub reservoir_size: u32,

    /// Size of the bilateral filter kernel used to smooth/denoise
    /// irradiance values.
    pub smooth_kernel_size: (u32, u32),

    /// How much of the final light contribution should be direct light.
    #[cfg_attr(feature = "egui", inspector(min = 0.0, max = 1.0))]
    pub direct_light_contrib: f32,

    /// How much of the final light contribution should be indirect light.
    #[cfg_attr(feature = "egui", inspector(min = 0.0, max = 1.0))]
    pub indirect_light_contrib: f32,

    /// Number of rays to cast when sampling the indirect light
    /// from direct light irradiance map.
    #[cfg_attr(feature = "egui", inspector(min = 0, max = 512))]
    pub indirect_rays_per_sample: i32,

    #[cfg_attr(feature = "egui", inspector(min = 1.0, max = 100.0))]
    pub indirect_rays_radius_factor: f32,
    /// How wide the crossfade between a pixel inside an occluder and one
    /// outside is, in probe cells, in the irradiance filter. 1 is one
    /// cell either side of the boundary.
    pub boundary_cells: f32,

    /// The least light a lamp may add to a probe, unshadowed (1.0 shows a
    /// sprite as drawn), for the probe to march toward it. A lamp that
    /// would add no more is not marched toward and adds nothing there. The
    /// marches are most of the probe pass's cost, and a far lamp's the
    /// longest. 0 skips only a lamp that adds nothing at all.
    pub least_light: f32,
}

impl Default for LightPassParams
{
    fn default() -> Self
    {
        Self {
            reservoir_size:              8,
            smooth_kernel_size:          (3, 3),
            direct_light_contrib:        0.5,
            indirect_light_contrib:      0.5,
            indirect_rays_per_sample:    32,
            indirect_rays_radius_factor: 3.5,
            boundary_cells:              1.0,
            least_light:                 0.0,
        }
    }
}

#[derive(Default, Debug, Resource, Copy, Clone, PartialEq)]
pub struct ComputedTargetSizes
{
    /// The window's size: the camera targets and the composite.
    pub primary_target_size:  Vec2,
    pub primary_target_isize: IVec2,
    pub primary_target_usize: UVec2,

    /// The lighting's screen: the window, scaled down to at most
    /// `lighting_max_height` rows. The probe
    /// grid, the filter and the passes' screen space are in its pixels.
    pub light_target_size:  Vec2,
    pub light_target_isize: IVec2,
    pub light_target_usize: UVec2,

    pub sdf_target_size:  Vec2,
    pub sdf_target_isize: IVec2,
    pub sdf_target_usize: UVec2,

    pub coarse_sdf_target_usize: UVec2,

    pub probe_grid_size:  Vec2,
    pub probe_grid_isize: IVec2,
    pub probe_grid_usize: UVec2,
}

impl ComputedTargetSizes
{
    pub fn from_window(window: &Window, params: &TargetScalingParams) -> Self
    {
        let primary_size = Vec2::new(
            window.physical_width() as f32 / window.scale_factor(),
            window.physical_height() as f32 / window.scale_factor(),
        );

        let mut sizes = Self::default();

        sizes.primary_target_size = primary_size;
        sizes.primary_target_isize = sizes.primary_target_size.as_ivec2();
        sizes.primary_target_usize = sizes.primary_target_size.as_uvec2();

        // Whole pixels, so the passes' screen is the size of the targets
        // they write and the composite stretches them over the window.
        let scale = match params.lighting_max_height {
            Some(rows) if primary_size.y > rows as f32 => rows as f32 / primary_size.y,
            _ => 1.0,
        };
        sizes.light_target_size = (primary_size * scale).floor().max(Vec2::ONE);
        sizes.light_target_isize = sizes.light_target_size.as_ivec2();
        sizes.light_target_usize = sizes.light_target_size.as_uvec2();

        sizes.sdf_target_size = primary_size * params.sdf_scale;
        sizes.sdf_target_isize =
            util::align_to_work_group_grid(sizes.sdf_target_size.ceil().as_ivec2());
        sizes.sdf_target_usize = sizes.sdf_target_isize.as_uvec2();

        sizes.coarse_sdf_target_usize = util::align_to_work_group_grid(
            (primary_size * params.coarse_sdf_scale).ceil().as_ivec2(),
        )
        .as_uvec2();

        sizes.probe_grid_isize = util::align_to_work_group_grid(
            (sizes.light_target_size / (GI_SCREEN_PROBE_SIZE as f32))
                .ceil()
                .as_ivec2(),
        );
        sizes.probe_grid_size = sizes.probe_grid_isize.as_vec2();
        sizes.probe_grid_usize = sizes.probe_grid_isize.as_uvec2();

        sizes
    }

    pub fn is_valid(&self) -> bool
    {
        self.primary_target_usize.x > 0
            && self.primary_target_usize.y > 0
            && self.light_target_usize.x > 0
            && self.light_target_usize.y > 0
            && self.sdf_target_usize.x > 0
            && self.sdf_target_usize.y > 0
            && self.coarse_sdf_target_usize.x > 0
            && self.coarse_sdf_target_usize.y > 0
            && self.probe_grid_usize.x > 0
            && self.probe_grid_usize.y > 0
    }
}

#[cfg(test)]
mod tests
{
    use bevy::window::WindowResolution;

    use super::*;

    fn sizes(width: u32, height: u32, lighting_max_height: Option<u32>) -> ComputedTargetSizes
    {
        let window = Window {
            resolution: WindowResolution::new(width, height),
            ..default()
        };
        ComputedTargetSizes::from_window(
            &window,
            &TargetScalingParams {
                lighting_max_height,
                ..default()
            },
        )
    }

    #[test]
    fn with_no_cap_the_light_is_the_window()
    {
        let s = sizes(2560, 1374, None);
        assert_eq!(s.light_target_size, s.primary_target_size);
        assert_eq!(s.light_target_usize, UVec2::new(2560, 1374));
        // One probe per 4x4 pixels, rounded up to whole work groups of 8.
        assert_eq!(s.probe_grid_usize, UVec2::new(640, 344));
    }

    #[test]
    fn a_window_taller_than_the_cap_is_lit_at_the_cap_in_its_shape()
    {
        let s = sizes(3840, 2160, Some(1080));
        assert_eq!(s.primary_target_usize, UVec2::new(3840, 2160));
        assert_eq!(s.light_target_usize, UVec2::new(1920, 1080));
        assert_eq!(s.light_target_size, Vec2::new(1920.0, 1080.0));
        assert_eq!(s.probe_grid_usize, UVec2::new(480, 272));
        // The SDF still follows the window.
        assert_eq!(s.sdf_target_usize, sizes(3840, 2160, None).sdf_target_usize);
        assert!(s.is_valid());
    }

    #[test]
    fn a_window_no_taller_than_the_cap_is_lit_whole()
    {
        for height in [720, 1080] {
            let s = sizes(1920, height, Some(1080));
            assert_eq!(s.light_target_usize, UVec2::new(1920, height));
        }
    }

    #[test]
    fn a_cap_of_zero_rows_keeps_a_pixel()
    {
        let s = sizes(100, 100, Some(0));
        assert_eq!(s.light_target_usize, UVec2::ONE);
        assert!(s.is_valid());
    }
}
