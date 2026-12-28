use bevy::asset::{embedded_asset, AssetEventSystems};
use bevy::prelude::*;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_resource::ExtractResourcePlugin;
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderContext, RenderGraph, RenderGraphSystems};
use bevy::render::{Render, RenderApp, RenderSystems};
use bevy::shader::load_shader_library;
use bevy::sprite_render::Material2dPlugin;
use bevy::window::{PrimaryWindow, WindowResized};

use crate::gi::compositing::{
    setup_post_processing_camera,
    system_apply_light_fog,
    CameraTargets,
    LightFog,
    PostProcessingMaterial,
};
use crate::gi::constants::*;
use crate::gi::custom_sdf::{compose_custom_sdfs, home_sdf_pass, CustomSdfs};
use crate::gi::emissive::{system_point_emissives_at_the_light, EmissiveMaterial};
use crate::gi::pipeline::{
    system_queue_bind_groups,
    system_setup_gi_pipeline,
    LightPassPipeline,
    LightPassPipelineBindGroups,
};
use crate::gi::pipeline_assets::{
    load_embedded_shader,
    system_extract_pipeline_assets,
    system_load_embedded_shader_dependencies,
    system_prepare_pipeline_assets,
    EmbeddedShaderDependencies,
    LightPassPipelineAssets,
};
use crate::gi::resource::ComputedTargetSizes;
use crate::prelude::BevyMagicLight2DSettings;

mod constants;
pub mod custom_sdf;
/// The render targets the passes write, for an app that reads one of them:
/// the SDF, to collide particles with what blocks light.
pub use self::pipeline::{GiTargets, GiTargetsWrapper};
mod occluder_merge;
mod outline_lists;
mod pipeline;
mod pipeline_assets;
mod types_gpu;

pub mod compositing;
pub mod emissive;
pub mod render_layer;
pub mod resource;
pub mod types;
pub mod util;

const WORKGROUP_SIZE: u32 = 8;

pub struct BevyMagicLight2DPlugin;

impl Plugin for BevyMagicLight2DPlugin
{
    fn build(&self, app: &mut App)
    {
        app.add_plugins((
            ExtractResourcePlugin::<GiTargetsWrapper>::default(),
            Material2dPlugin::<PostProcessingMaterial>::default(),
            Material2dPlugin::<EmissiveMaterial>::default(),
        ))
        .init_resource::<CameraTargets>()
        .init_resource::<GiTargetsWrapper>()
        .init_resource::<BevyMagicLight2DSettings>()
        .init_resource::<ComputedTargetSizes>()
        .init_resource::<EmbeddedShaderDependencies>()
        .init_resource::<LightFog>()
        .add_systems(
            Last,
            (system_apply_light_fog, system_point_emissives_at_the_light),
        )
        .add_systems(
            PreStartup,
            (
                system_load_embedded_shader_dependencies,
                detect_target_sizes,
                system_setup_gi_pipeline.after(detect_target_sizes),
                setup_post_processing_camera.after(system_setup_gi_pipeline),
            )
                .chain(),
        )
        .add_systems(PreUpdate, handle_window_resize)
        .add_systems(
            PostUpdate,
            (compose_custom_sdfs, home_sdf_pass.before(AssetEventSystems)),
        );

        // Library shaders, imported by the others at their embedded paths
        // Use load_shader_library! for synchronous loading to avoid race conditions
        load_shader_library!(app, "shaders/gi_attenuation.wesl");
        load_shader_library!(app, "shaders/gi_camera.wesl");
        load_shader_library!(app, "shaders/gi_halton.wesl");
        load_shader_library!(app, "shaders/gi_math.wesl");
        load_shader_library!(app, "shaders/gi_raymarch.wesl");
        load_shader_library!(app, "shaders/gi_types.wesl");
        // Pipeline shaders (loaded as assets, referenced by handle)
        embedded_asset!(app, "shaders/gi_emissive.wesl");
        embedded_asset!(app, "shaders/gi_post_processing.wesl");
        embedded_asset!(app, "shaders/gi_sdf.wesl");
        embedded_asset!(app, "shaders/gi_ss_blend.wesl");
        embedded_asset!(app, "shaders/gi_ss_bounce.wesl");
        embedded_asset!(app, "shaders/gi_ss_filter.wesl");
        embedded_asset!(app, "shaders/gi_ss_probe.wesl");
        let passes = ["gi_sdf.wesl", "gi_ss_probe.wesl"]
            .map(|pass| load_embedded_shader(app.world().resource::<AssetServer>(), pass));
        let sdfs = CustomSdfs::new(
            &mut app.world_mut().resource_mut::<Assets<Shader>>(),
            passes,
        );
        app.insert_resource(sdfs);

        let render_app = app.sub_app_mut(RenderApp);
        render_app
            .add_systems(ExtractSchedule, system_extract_pipeline_assets)
            .add_systems(
                Render,
                (
                    system_prepare_pipeline_assets.in_set(RenderSystems::Prepare),
                    system_queue_bind_groups.in_set(RenderSystems::Queue),
                ),
            )
            // 0.19: render-graph `Node` -> a system in the root `RenderGraph` schedule.
            // The GI compute pass is global (not per-view), so it lives in the top-level
            // schedule rather than `Core2d`. Placing it in `Begin` (chained before
            // `Render`) makes its command buffer submit before the cameras' main passes
            // (command buffers flush in topological system order), preserving the old
            // `add_node_edge(.., CameraDriverLabel)` ordering and its one-frame latency.
            .add_systems(RenderGraph, light_pass_2d.in_set(RenderGraphSystems::Begin));
    }

    fn finish(&self, app: &mut App)
    {
        let render_app = app.sub_app_mut(RenderApp);
        render_app
            .init_resource::<LightPassPipeline>()
            .init_resource::<LightPassPipelineAssets>()
            .init_resource::<ComputedTargetSizes>();
    }
}

#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub fn handle_window_resize(

    mut assets_mesh:     ResMut<Assets<Mesh>>,
    mut assets_material: ResMut<Assets<PostProcessingMaterial>>,
    mut assets_image:    ResMut<Assets<Image>>,

    query_window: Query<&Window, With<PrimaryWindow>>,

        res_plugin_config:      Res<BevyMagicLight2DSettings>,
    mut res_target_sizes:       ResMut<ComputedTargetSizes>,
    mut res_gi_targets_wrapper: ResMut<GiTargetsWrapper>,
    mut res_camera_targets:     ResMut<CameraTargets>,

    mut window_resized_evr: MessageReader<WindowResized>,
) {
    // A resize, or a change of the settings that may scale a target.
    let resized = window_resized_evr.read().count() > 0;
    if !resized && !res_plugin_config.is_changed() {
        return;
    }
    let window = query_window
        .single()
        .expect("Expected exactly one primary window");

    let new_sizes =
        ComputedTargetSizes::from_window(window, &res_plugin_config.target_scaling_params);

    if !new_sizes.is_valid() || new_sizes == *res_target_sizes {
        return;
    }

    // The window's own targets follow the window alone: a new cap on the
    // lighting's height makes the light's targets anew and leaves them be.
    let window_changed = new_sizes.primary_target_usize != res_target_sizes.primary_target_usize;
    *res_target_sizes = new_sizes;

    if window_changed {
        assets_mesh.insert(
            POST_PROCESSING_RECT.id(),
            Mesh::from(Rectangle::new(
                res_target_sizes.primary_target_size.x,
                res_target_sizes.primary_target_size.y,
            )),
        ).expect("failed to insert mesh");
    }

    assets_material.insert(
        POST_PROCESSING_MATERIAL.id(),
        PostProcessingMaterial::create(&res_camera_targets, &res_gi_targets_wrapper),
    ).expect("failed to insert material");

    *res_gi_targets_wrapper = GiTargetsWrapper{targets: Some(GiTargets::create(&mut assets_image, &res_target_sizes))};
    if window_changed {
        *res_camera_targets = CameraTargets::create(&mut assets_image, &res_target_sizes);
    }
}

#[rustfmt::skip]
pub fn detect_target_sizes(
        query_window:      Query<&Window, With<PrimaryWindow>>,

        res_plugin_config: Res<BevyMagicLight2DSettings>,
    mut res_target_sizes:  ResMut<ComputedTargetSizes>,
)
{
    let window = query_window.single().expect("Expected exactly one primary window");
    *res_target_sizes = ComputedTargetSizes::from_window(window, &res_plugin_config.target_scaling_params);
}

#[rustfmt::skip]
fn light_pass_2d(world: &World, mut render_context: RenderContext) {
        if let Some(pipeline_bind_groups) = world.get_resource::<LightPassPipelineBindGroups>() {
            let pipeline_cache = world.resource::<PipelineCache>();
            let pipeline = world.resource::<LightPassPipeline>();
            let target_sizes = world.resource::<ComputedTargetSizes>();

            if let (
                Some(sdf_pipeline),
                Some(ss_probe_pipeline),
                Some(ss_bounce_pipeline),
                Some(ss_blend_pipeline),
                Some(ss_filter_pipeline),
            ) = (
                pipeline_cache.get_compute_pipeline(pipeline.sdf_pipeline),
                pipeline_cache.get_compute_pipeline(pipeline.ss_probe_pipeline),
                pipeline_cache.get_compute_pipeline(pipeline.ss_bounce_pipeline),
                pipeline_cache.get_compute_pipeline(pipeline.ss_blend_pipeline),
                pipeline_cache.get_compute_pipeline(pipeline.ss_filter_pipeline),
            ) {
                let sdf_grid = target_sizes.sdf_target_usize / WORKGROUP_SIZE;
                let probe_grid = target_sizes.probe_grid_usize / WORKGROUP_SIZE;
                let filter_grid = util::align_to_work_group_grid(target_sizes.light_target_isize).as_uvec2() / WORKGROUP_SIZE;

                // One compute pass each, so a GPU timestamp (`RenderDiagnosticsPlugin`,
                // `render/gi_*/elapsed_gpu`) reads what each stage costs.
                let stages = [
                    ("gi_sdf", sdf_pipeline, &pipeline_bind_groups.sdf_bind_group, sdf_grid),
                    ("gi_ss_probe", ss_probe_pipeline, &pipeline_bind_groups.ss_probe_bind_group, probe_grid),
                    ("gi_ss_bounce", ss_bounce_pipeline, &pipeline_bind_groups.ss_bounce_bind_group, probe_grid),
                    ("gi_ss_blend", ss_blend_pipeline, &pipeline_bind_groups.ss_blend_bind_group, probe_grid),
                    ("gi_ss_filter", ss_filter_pipeline, &pipeline_bind_groups.ss_filter_bind_group, filter_grid),
                ];

                let diagnostics = render_context.diagnostic_recorder();
                let diagnostics = diagnostics.as_deref();
                for (label, compute_pipeline, bind_group, grid) in stages {
                    let mut pass = render_context
                        .command_encoder()
                        .begin_compute_pass(&ComputePassDescriptor { label: Some(label), ..default() });
                    let span = diagnostics.pass_span(&mut pass, label);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.set_pipeline(compute_pipeline);
                    pass.dispatch_workgroups(grid.x, grid.y, 1);
                    span.end(&mut pass);
                }
            }
        } else {
            log::debug!("Failed to get bind groups");
        }
}
