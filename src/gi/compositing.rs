use bevy::asset::uuid_handle;
use bevy::camera::visibility::RenderLayers;
use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::reflect::TypePath;
use bevy::render::render_resource::{
    AsBindGroup,
    BlendComponent,
    BlendFactor,
    BlendOperation,
    BlendState,
    Extent3d,
    RenderPipelineDescriptor,
    SpecializedMeshPipelineError,
    TextureDescriptor,
    TextureDimension,
    TextureFormat,
    TextureUsages,
};
use bevy::shader::ShaderRef;
use bevy::sprite_render::{Material2d, Material2dKey, Material2dPipeline};

use crate::gi::constants::{POST_PROCESSING_MATERIAL, POST_PROCESSING_RECT};
use crate::gi::pipeline::GiTargetsWrapper;
use crate::gi::render_layer;
use crate::gi::resource::ComputedTargetSizes;

#[derive(Component)]
pub struct PostProcessingQuad;

#[rustfmt::skip]
#[derive(AsBindGroup, Clone, TypePath, Asset)]
pub struct PostProcessingMaterial {
    #[texture(0)]
    #[sampler(1)]
    floor_image:       Handle<Image>,

    #[texture(2)]
    #[sampler(3)]
    walls_image:       Handle<Image>,

    #[texture(4)]
    #[sampler(5)]
    objects_image:     Handle<Image>,

    #[texture(6)]
    #[sampler(7)]
    irradiance_image:  Handle<Image>,

    /// What lies far behind the play ([`CameraTargets::far_target`]).
    #[texture(9)]
    #[sampler(10)]
    far_image:         Handle<Image>,

    /// The [`LightFog`], as [`LightFog::packed`] packs it.
    #[uniform(8)]
    fog:               Vec4,
}

/// A thin fog that light shows in: where a lamp's light passes through empty
/// space it is seen, so a cone reads as a beam and a carried light has a
/// halo. The fog is the light at each place times `density`, added to the
/// picture. With `density` at 0 there is none.
#[derive(Resource, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Resource, Default)]
pub struct LightFog
{
    /// How much of the light at a place the fog there gives back, 0 for no
    /// fog.
    pub density:       f32,
    /// The light that makes no fog: the fog shows what is brighter than
    /// this, so a sky's even light is no haze over everything.
    pub floor:         f32,
    /// How much of the fog is drawn over the play (the floor, the walls
    /// and the objects), 0 to 1: at 0 a thing in the play is clear of it.
    /// What is far behind ([`CameraTargets::far_target`]) has all of the fog
    /// in front of it, as empty space has.
    pub over_geometry: f32,
}

impl Default for LightFog
{
    fn default() -> Self
    {
        Self {
            density:       0.0,
            floor:         0.0,
            over_geometry: 0.0,
        }
    }
}

impl LightFog
{
    /// The fog as the shader reads it: density, floor, over_geometry.
    pub fn packed(&self) -> Vec4
    {
        Vec4::new(
            self.density.max(0.0),
            self.floor.max(0.0),
            self.over_geometry.clamp(0.0, 1.0),
            0.0,
        )
    }
}

/// Keeps the composite's material on the [`LightFog`]: after a change of the
/// fog, and after the material was made anew (a resize).
pub fn system_apply_light_fog(
    fog: Res<LightFog>,
    mut materials: ResMut<Assets<PostProcessingMaterial>>,
)
{
    let fog = fog.packed();
    let id = POST_PROCESSING_MATERIAL.id();
    if materials.get(id).is_none_or(|material| material.fog == fog) {
        return;
    }
    if let Some(mut material) = materials.get_mut(id) {
        material.fog = fog;
    }
}

impl PostProcessingMaterial
{
    pub fn create(camera_targets: &CameraTargets, gi_targets_wrapper: &GiTargetsWrapper) -> Self
    {
        Self {
            floor_image:      camera_targets.floor_target.clone(),
            walls_image:      camera_targets.walls_target.clone(),
            objects_image:    camera_targets.objects_target.clone(),
            far_image:        camera_targets.far_target.clone(),
            irradiance_image: gi_targets_wrapper
                .targets
                .as_ref()
                .expect("Targets must be initialized")
                .ss_filter_target
                .clone(),
            fog:              LightFog::default().packed(),
        }
    }
}

#[derive(Resource, Default)]
pub struct CameraTargets
{
    pub floor_target:   Handle<Image>,
    pub walls_target:   Handle<Image>,
    pub objects_target: Handle<Image>,
    /// What lies far behind the play, drawn by a camera of its own on
    /// [`CAMERA_LAYER_FAR`](crate::gi::render_layer::CAMERA_LAYER_FAR): put
    /// under the other three, lit as they are, and behind the light fog.
    pub far_target:     Handle<Image>,
}

impl CameraTargets
{
    pub fn create(images: &mut Assets<Image>, sizes: &ComputedTargetSizes) -> Self
    {
        let target_size = Extent3d {
            width: sizes.primary_target_usize.x,
            height: sizes.primary_target_usize.y,
            ..default()
        };

        let mut floor_image = Image {
            texture_descriptor: TextureDescriptor {
                label:           Some("target_floor"),
                size:            target_size,
                dimension:       TextureDimension::D2,
                // No ceiling at white: an emissive thing is drawn into it
                // divided by the light, which is far past 1.0 in the dark
                // (`crate::gi::emissive`). The camera that draws it is HDR.
                format:          TextureFormat::Rgba16Float,
                mip_level_count: 1,
                sample_count:    1,
                usage:           TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::RENDER_ATTACHMENT,
                view_formats:    &[],
            },
            ..default()
        };
        let mut walls_image = Image {
            texture_descriptor: TextureDescriptor {
                label:           Some("target_walls"),
                size:            target_size,
                dimension:       TextureDimension::D2,
                format:          TextureFormat::Rgba8UnormSrgb,
                mip_level_count: 1,
                sample_count:    1,
                usage:           TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::RENDER_ATTACHMENT,
                view_formats:    &[],
            },
            ..default()
        };

        let mut objects_image = Image {
            texture_descriptor: TextureDescriptor {
                label:           Some("target_objects"),
                size:            target_size,
                dimension:       TextureDimension::D2,
                format:          TextureFormat::Rgba8UnormSrgb,
                mip_level_count: 1,
                sample_count:    1,
                usage:           TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::RENDER_ATTACHMENT,
                view_formats:    &[],
            },
            ..default()
        };

        let mut far_image = Image {
            texture_descriptor: TextureDescriptor {
                label:           Some("target_far"),
                size:            target_size,
                dimension:       TextureDimension::D2,
                format:          TextureFormat::Rgba8UnormSrgb,
                mip_level_count: 1,
                sample_count:    1,
                usage:           TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::RENDER_ATTACHMENT,
                view_formats:    &[],
            },
            ..default()
        };

        // Fill images data with zeroes.
        far_image.resize(target_size);
        floor_image.resize(target_size);
        walls_image.resize(target_size);
        objects_image.resize(target_size);

        let floor_image_handle: Handle<Image> =
            uuid_handle!("00000000-0000-0000-7eaa-ba93303b6d49");
        let walls_image_handle: Handle<Image> =
            uuid_handle!("00000000-0000-0000-64d0-bc09795f4529");
        let objects_image_handle: Handle<Image> =
            uuid_handle!("00000000-0000-0000-2975-992c477c86fa");

        let far_image_handle: Handle<Image> = uuid_handle!("00000000-0000-0000-5fa2-3c1d90b47e61");
        images
            .insert(far_image_handle.id(), far_image)
            .expect("failed to insert image");
        images
            .insert(floor_image_handle.id(), floor_image)
            .expect("failed to insert image");
        images
            .insert(walls_image_handle.id(), walls_image)
            .expect("failed to insert image");
        images
            .insert(objects_image_handle.id(), objects_image)
            .expect("failed to insert image");

        Self {
            floor_target:   floor_image_handle,
            walls_target:   walls_image_handle,
            objects_target: objects_image_handle,
            far_target:     far_image_handle,
        }
    }
}

impl Material2d for PostProcessingMaterial
{
    fn fragment_shader() -> ShaderRef
    {
        "embedded://bevy_magic_light_2d/gi/shaders/gi_post_processing.wesl".into()
    }

    fn specialize(
        _pipeline: &Material2dPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: Material2dKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError>
    {
        // Alpha blending so transparent areas (no geometry) show stars underneath.
        let blend = BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::SrcAlpha,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation:  BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation:  BlendOperation::Add,
            },
        };
        if let Some(ref mut fragment) = descriptor.fragment {
            for target in &mut fragment.targets {
                if let Some(ref mut state) = target {
                    state.blend = Some(blend);
                }
            }
        }

        Ok(())
    }
}

#[rustfmt::skip]
pub fn setup_post_processing_camera(
    mut commands:                  Commands,
    mut meshes:                    ResMut<Assets<Mesh>>,
    mut materials:                 ResMut<Assets<PostProcessingMaterial>>,
    mut images:                    ResMut<Assets<Image>>,
    mut camera_targets:            ResMut<CameraTargets>,

    target_sizes:                 Res<ComputedTargetSizes>,
    gi_targets_wrapper:           Res<GiTargetsWrapper>,
) {

    let quad =  Mesh::from(Rectangle::new(
        target_sizes.primary_target_size.x,
        target_sizes.primary_target_size.y,
    ));

    meshes.insert(POST_PROCESSING_RECT.id(), quad).expect("failed to insert mesh");

    *camera_targets = CameraTargets::create(&mut images, &target_sizes);

    let material = PostProcessingMaterial::create(&camera_targets, &gi_targets_wrapper);
    materials.insert(POST_PROCESSING_MATERIAL.id(), material).expect("failed to insert material");

    // This specifies the layer used for the post processing camera, which
    // will be attached to the post processing camera and 2d quad.
    let layer = RenderLayers::from_layers(render_layer::CAMERA_LAYER_POST_PROCESSING);

    commands.spawn((
        PostProcessingQuad,
        Mesh2d(POST_PROCESSING_RECT.clone()),
        MeshMaterial2d(POST_PROCESSING_MATERIAL.clone()),
        Transform::from_translation(Vec3::new(0.0, 0.0, 1.5)),
        layer.clone(),
    ));

    commands.spawn((
        Name::new("post_processing_camera"),
        Camera2d,
        Camera{
            order: 1,
            ..default()
        },
        // Ensure pixel-scale projection matches the post-processing quad size
        Projection::Orthographic(OrthographicProjection::default_2d()),
        Bloom {
            intensity: 0.1,
            ..default()
        },
        layer
    ))
    .insert((
        PostProcessingQuad,
        Mesh2d(POST_PROCESSING_RECT.clone()),
        MeshMaterial2d(POST_PROCESSING_MATERIAL.clone()),
        Transform::from_translation(Vec3::new(0.0, 0.0, 1.5)),
    ));
}

#[cfg(test)]
mod tests
{
    use super::*;

    #[test]
    fn fog_is_packed_within_its_bounds()
    {
        let fog = LightFog {
            density:       -1.0,
            floor:         -1.0,
            over_geometry: 3.0,
        };
        assert_eq!(fog.packed(), Vec4::new(0.0, 0.0, 1.0, 0.0));
        assert_eq!(LightFog::default().packed().x, 0.0);
    }
}
