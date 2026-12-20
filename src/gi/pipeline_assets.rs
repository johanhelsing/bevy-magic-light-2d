use std::path::Path;

use bevy::asset::io::AssetSourceId;
use bevy::asset::AssetPath;
use bevy::prelude::*;
use bevy::render::render_resource::{StorageBuffer, UniformBuffer};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::Extract;
use rand::RngExt;

use crate::gi::constants::{GI_SCREEN_PROBE_SIZE, SDF_CULL_MARGIN, SDF_VIEW_SCALE};
use crate::gi::custom_sdf::CustomSdfs;
use crate::gi::occluder_merge::{OccluderBox, RowMerger};
use crate::gi::outline_lists::OutlineLists;
use crate::gi::resource::ComputedTargetSizes;
use crate::gi::types::{
    LightDimmer,
    LightOccluder2D,
    OmniLightSource2D,
    SkyShade2D,
    SkyShadeGrid2D,
    SkylightLight2D,
};
use crate::gi::types_gpu::{
    GpuCameraParams,
    GpuLightOccluder2D,
    GpuLightOccluderBuffer,
    GpuLightPassParams,
    GpuLightSourceBuffer,
    GpuOmniLightSource,
    GpuProbeDataBuffer,
    GpuSkyGridBuffer,
    GpuSkyShade,
    GpuSkyShadeBuffer,
};
use crate::prelude::BevyMagicLight2DSettings;
use crate::FloorCamera;

#[rustfmt::skip]
#[derive(Default, Resource)]
pub(crate) struct EmbeddedShaderDependencies {
    loaded_shaders: Vec<Handle<Shader>>,
}

#[rustfmt::skip]
pub(crate) fn system_load_embedded_shader_dependencies(
    mut embedded_shader_deps: ResMut<EmbeddedShaderDependencies>,
    asset_server: Res<AssetServer>,
) {
    embedded_shader_deps.loaded_shaders.push(load_embedded_shader(&asset_server, "gi_attenuation.wesl"));
    embedded_shader_deps.loaded_shaders.push(load_embedded_shader(&asset_server, "gi_camera.wesl"));
    embedded_shader_deps.loaded_shaders.push(load_embedded_shader(&asset_server, "gi_halton.wesl"));
    embedded_shader_deps.loaded_shaders.push(load_embedded_shader(&asset_server, "gi_math.wesl"));
    embedded_shader_deps.loaded_shaders.push(load_embedded_shader(&asset_server, "gi_post_processing.wesl"));
    embedded_shader_deps.loaded_shaders.push(load_embedded_shader(&asset_server, "gi_raymarch.wesl"));
    embedded_shader_deps.loaded_shaders.push(load_embedded_shader(&asset_server, "gi_types.wesl"));
}

pub(crate) fn load_embedded_shader(asset_server: &AssetServer, shader_file: &str)
    -> Handle<Shader>
{
    let source = AssetSourceId::from("embedded");
    let path = Path::new("bevy_magic_light_2d").join("gi/shaders/");
    asset_server.load(AssetPath::from_path(&path.join(shader_file)).with_source(&source))
}

#[rustfmt::skip]
#[derive(Default, Resource)]
pub struct LightPassPipelineAssets {
    pub camera_params:     UniformBuffer<GpuCameraParams>,
    pub light_pass_params: UniformBuffer<GpuLightPassParams>,
    pub light_sources:     StorageBuffer<GpuLightSourceBuffer>,
    pub light_occluders:   StorageBuffer<GpuLightOccluderBuffer>,
    pub probes:            StorageBuffer<GpuProbeDataBuffer>,
    pub sky_shades:        StorageBuffer<GpuSkyShadeBuffer>,
    pub sky_grids:         StorageBuffer<GpuSkyGridBuffer>,
}

impl LightPassPipelineAssets
{
    pub fn write_buffer(&mut self, device: &RenderDevice, queue: &RenderQueue)
    {
        self.light_sources.write_buffer(device, queue);
        self.light_occluders.write_buffer(device, queue);
        self.camera_params.write_buffer(device, queue);
        self.light_pass_params.write_buffer(device, queue);
        self.probes.write_buffer(device, queue);
        self.sky_shades.write_buffer(device, queue);
        self.sky_grids.write_buffer(device, queue);
    }
}

#[rustfmt::skip]
pub fn system_prepare_pipeline_assets(
    render_device:         Res<RenderDevice>,
    render_queue:          Res<RenderQueue>,
    mut gi_compute_assets: ResMut<LightPassPipelineAssets>,
) {
    gi_compute_assets.write_buffer(&render_device, &render_queue);
}

#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn system_extract_pipeline_assets(
    res_light_settings:         Extract<Res<BevyMagicLight2DSettings>>,
    res_target_sizes:           Extract<Res<ComputedTargetSizes>>,
    res_custom_sdfs:            Extract<Res<CustomSdfs>>,

    query_lights:               Extract<Query<(&GlobalTransform, &OmniLightSource2D, Option<&LightDimmer>, &InheritedVisibility, &ViewVisibility)>>,
    query_occluders:            Extract<Query<(&LightOccluder2D, &GlobalTransform, &InheritedVisibility, &ViewVisibility)>>,
    query_camera:               Extract<Query<(&Camera, &GlobalTransform), With<FloorCamera>>>,
    query_shades:               Extract<Query<(&GlobalTransform, &SkyShade2D, Option<&SkyShadeGrid2D>, &InheritedVisibility)>>,
    query_skylight_light:       Extract<Query<&SkylightLight2D>>,

    mut gpu_target_sizes:       ResMut<ComputedTargetSizes>,
    mut gpu_pipeline_assets:    ResMut<LightPassPipelineAssets>,
    mut gpu_frame_counter:      Local<i32>,
    mut occluder_rows:          Local<RowMerger>,
    mut outline_lists:          Local<OutlineLists>,
) {
    let light_pass_config = &res_light_settings.light_pass_params;

    *gpu_target_sizes = **res_target_sizes;

    {
        let light_sources = gpu_pipeline_assets.light_sources.get_mut();
        let mut rng = rand::rng();
        light_sources.count = 0;
        light_sources.data.clear();
        for (transform, light_source, dimmer, hviz, vviz) in query_lights.iter() {
            let dimmed = dimmer.map_or(1.0, |dimmer| dimmer.0.max(0.0));
            if hviz.get() && vviz.get() && dimmed > 0.0 {
                light_sources.count += 1;
                light_sources.data.push(GpuOmniLightSource::new(
                    OmniLightSource2D {
                        intensity: dimmed
                            * (light_source.intensity
                                + rng.random_range(-1.0..1.0) * light_source.jitter_intensity),
                        ..*light_source
                    },
                    Vec2::new(
                        transform.translation().x
                            + rng.random_range(-1.0..1.0) * light_source.jitter_translation,
                        transform.translation().y
                            + rng.random_range(-1.0..1.0) * light_source.jitter_translation,
                    ),
                ));
            }
        }
    }

    // The SDF pass measures every texel against every occluder it is given,
    // so it gets only those near the area the SDF covers. A farther one can
    // only shorten march steps near the SDF's edge, never add or remove a hit
    // (a march stops where it leaves the SDF); the margin keeps even that off.
    // Then each row of touching tiles goes as one box (`occluder_merge`).
    let sdf_area = query_camera.single().ok().map(|(camera, transform)| {
        let view: Mat4 = transform.affine().into();
        let world_from_ndc = view * camera.clip_from_view().inverse();
        let corners = [Vec2::new(-1.0, -1.0), Vec2::new(1.0, -1.0), Vec2::new(-1.0, 1.0), Vec2::new(1.0, 1.0)]
            .map(|c| (world_from_ndc * (c * SDF_VIEW_SCALE).extend(0.0).extend(1.0)).xy());
        let area = Rect::from_corners(corners[0], corners[3]).union(Rect::from_corners(corners[1], corners[2]));
        area.inflate(area.half_size().max_element() * SDF_CULL_MARGIN)
    });

    {
        let near: Vec<OccluderBox> = query_occluders
            .iter()
            .filter(|(occluder, global_transform, hviz, vviz)| {
                let center = global_transform.translation().xy();
                let reach = occluder.h_size.length();
                hviz.get()
                    && vviz.get()
                    && sdf_area.is_none_or(|area| (center - center.clamp(area.min, area.max)).length() <= reach)
            })
            .filter_map(|(occluder, global_transform, _, _)| {
                // A shape whose shader is not in the module yet casts
                // nothing until it is.
                let kind = match &occluder.sdf {
                    None => 0,
                    Some(shader) => res_custom_sdfs.kind(shader)?,
                };
                Some(OccluderBox {
                    center: global_transform.translation().xy(),
                    rotation: global_transform.rotation(),
                    h_extent: occluder.h_size,
                    radius: occluder.radius,
                    kind,
                    params: occluder.params,
                    lit_depth: occluder.lit_depth,
                    lit_floor: occluder.lit_floor,
                    lit_through: if occluder.lit_through { 1.0 } else { 0.0 },
                    face: occluder.face,
                    part: occluder.part,
                    ..default()
                })
            })
            .collect();
        let light_occluders = gpu_pipeline_assets.light_occluders.get_mut();
        light_occluders.data.clear();
        let merged;
        let boxes: &[OccluderBox] = if res_light_settings.merge_occluder_rows {
            occluder_rows.merge(near)
        } else {
            merged = near;
            &merged
        };
        // The pass walks the first `walked`; the rest are fills' outlines.
        let (boxes, walked) = outline_lists.lay_out(boxes);
        light_occluders.data.extend(boxes.iter().map(|b| GpuLightOccluder2D {
            center:   b.center,
            rotation: b.rotation.inverse().into(),
            h_extent: b.h_extent,
            radius:   b.radius,
            kind:     b.kind,
            params_a: Vec4::from_slice(&b.params[..4]),
            params_b: Vec4::from_slice(&b.params[4..]),
            lit_depth: b.lit_depth,
            lit_floor: b.lit_floor,
            lit_through: b.lit_through,
            face: b.face,
            part: b.part.gpu(),
            list_start: b.list_start,
            list_len: b.list_len,
            list_reach: b.list_reach,
        }));
        light_occluders.count = walked;
    }

    {
        // Every shade whose box reaches the area the light covers: one
        // whose center is far off it may still reach in, and one that does
        // not shades no probe. A shape whose shader is not in the module
        // yet shades nothing until it is.
        // A shade with a grid hands its corners to the grid buffer and says
        // where they start, none farther than its fade, past which a
        // distance says nothing more; one whose grid is not whole shades
        // nothing.
        let assets = &mut *gpu_pipeline_assets;
        let sky_shades = assets.sky_shades.get_mut();
        let sky_grids = assets.sky_grids.get_mut();
        sky_shades.data.clear();
        sky_grids.data.clear();
        if res_light_settings.shade_sky {
            for (transform, shade, grid, hviz) in query_shades.iter() {
                if !hviz.get() || shade.strength <= 0.0 {
                    continue;
                }
                let center = transform.translation().xy();
                let reach = match shade.sdf {
                    Some(_) => shade.h_size.x,
                    None => shade.h_size.length(),
                };
                if sdf_area.is_some_and(|area| !area.inflate(reach).contains(center)) {
                    continue;
                }
                let kind = match &shade.sdf {
                    None => 0,
                    Some(shader) => match res_custom_sdfs.kind(shader) {
                        Some(kind) => kind,
                        None => continue,
                    },
                };
                let (grid_size, grid_at) = match grid {
                    Some(grid) if grid.is_whole() => {
                        let at = sky_grids.data.len() as u32;
                        let most = if shade.fade > 0.0 { shade.fade } else { 1.0 };
                        sky_grids.data.extend(grid.walked.iter().map(|walked| walked.clamp(0.0, most)));
                        (grid.size, at)
                    }
                    Some(_) => continue,
                    None => (UVec2::ZERO, 0),
                };
                sky_shades.data.push(GpuSkyShade {
                    center,
                    rotation: transform.rotation().inverse().into(),
                    h_extent: shade.h_size,
                    radius:   shade.radius,
                    kind,
                    params_a: Vec4::from_slice(&shade.params[..4]),
                    params_b: Vec4::from_slice(&shade.params[4..]),
                    strength: shade.strength.min(1.0),
                    fade:     shade.fade.max(0.0),
                    grid_size,
                    grid_at,
                });
            }
        }
        sky_shades.count = sky_shades.data.len() as u32;
        sky_grids.count = sky_grids.data.len() as u32;
    }

    {
        if let Ok((camera, camera_global_transform)) = query_camera.single() {
            let camera_params = gpu_pipeline_assets.camera_params.get_mut();
            let projection = camera.clip_from_view();
            let inverse_projection = projection.inverse();
            let view: Mat4 = camera_global_transform.affine().into();
            let inverse_view = view.inverse();

            camera_params.view_proj = projection * inverse_view;
            camera_params.inverse_view_proj = view * inverse_projection;
            // The passes' screen is the lighting's, the window scaled down
            // to at most `lighting_max_height` rows.
            camera_params.screen_size = gpu_target_sizes.light_target_size;
            camera_params.screen_size_inv = 1.0 / gpu_target_sizes.light_target_size;

            camera_params.sdf_scale     = Vec2::splat(SDF_VIEW_SCALE);
            camera_params.inv_sdf_scale = Vec2::splat(1. / SDF_VIEW_SCALE);

            // Compute world units per pixel from the camera's projection.
            // inverse_view_proj maps NDC to world. NDC spans [-1,1] = 2 units.
            let ndc_top_right = view * inverse_projection * Vec4::new(1.0, 1.0, 0.0, 1.0);
            let ndc_bot_left  = view * inverse_projection * Vec4::new(-1.0, -1.0, 0.0, 1.0);
            let world_extent = (ndc_top_right.xy() - ndc_bot_left.xy()).abs();
            camera_params.pixel_world_size = world_extent / camera_params.screen_size;

            let probes = gpu_pipeline_assets.probes.get_mut();
            probes.data[*gpu_frame_counter as usize].camera_pose =
                camera_global_transform.translation().truncate();
        } else {
            log::warn!("Failed to get camera");
            let probes = gpu_pipeline_assets.probes.get_mut();
            probes.data[*gpu_frame_counter as usize].camera_pose = Vec2::ZERO;
        }
    }

    {
        let light_pass_params = gpu_pipeline_assets.light_pass_params.get_mut();
        light_pass_params.frame_counter = *gpu_frame_counter;
        light_pass_params.probe_size = GI_SCREEN_PROBE_SIZE;
        light_pass_params.probe_atlas_cols            = gpu_target_sizes.probe_grid_isize.x;
        light_pass_params.probe_atlas_rows            = gpu_target_sizes.probe_grid_isize.y;
        light_pass_params.reservoir_size              = light_pass_config.reservoir_size;
        light_pass_params.smooth_kernel_size_h        = light_pass_config.smooth_kernel_size.0;
        light_pass_params.smooth_kernel_size_w        = light_pass_config.smooth_kernel_size.1;
        light_pass_params.direct_light_contrib        = light_pass_config.direct_light_contrib;
        light_pass_params.indirect_light_contrib      = light_pass_config.indirect_light_contrib;
        light_pass_params.indirect_rays_radius_factor = light_pass_config.indirect_rays_radius_factor;
        light_pass_params.indirect_rays_per_sample    = light_pass_config.indirect_rays_per_sample;
        light_pass_params.boundary_cells              = light_pass_config.boundary_cells;
        light_pass_params.least_light                 = light_pass_config.least_light;
    }

    {
        let light_pass_params = gpu_pipeline_assets.light_pass_params.get_mut();
        light_pass_params.skylight_color = Vec3::splat(0.0);
        for new_gi_state in query_skylight_light.iter() {
            // Linear, as the light math is.
            let linear = new_gi_state.color.to_linear();
            light_pass_params.skylight_color.x += linear.red * new_gi_state.intensity;
            light_pass_params.skylight_color.y += linear.green * new_gi_state.intensity;
            light_pass_params.skylight_color.z += linear.blue * new_gi_state.intensity;
        }
    }

    *gpu_frame_counter = (*gpu_frame_counter + 1) % (GI_SCREEN_PROBE_SIZE * GI_SCREEN_PROBE_SIZE);
}
