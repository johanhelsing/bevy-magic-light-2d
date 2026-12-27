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
    #[texture(10)]
    #[sampler(11)]
    far_image:         Handle<Image>,

    /// The [`DisplayCurve`], as [`DisplayCurve::packed`] packs it.
    #[uniform(8)]
    curve:             Vec4,

    /// The [`LightFog`], as [`LightFog::packed`] packs it.
    #[uniform(9)]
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

/// How the lit world's light becomes the screen's colors: what a color past
/// white looks like. The light is linear and has no ceiling, a lamp's may be
/// many times a sprite as drawn, and a screen stops at white.
///
/// A channel of a lit color that is under the knee ([`DisplayCurve::KNEE`])
/// is shown as it is, so a sprite in light of 1.0 shows as drawn, but for
/// its palest colors: those, white among them, are past the knee already and
/// show a little dimmer. Past the knee a channel rolls off in place of being
/// cut at white: it bends up to 1.0, which it is at from about six times the
/// light of a sprite as drawn. Each channel does so alone. So a hue is kept
/// until its brightest channel is near white, and then shifts as the others
/// catch up: a warm lamp's light goes through yellow to white, a Crystal's
/// blue through cyan, as they did when the light was cut at white, but with
/// no edge where each channel stops.
///
/// `mood` mixes in a filmic curve (the fitted ACES) over the whole range,
/// which deepens the dark end and the contrast with it:
/// 0 is none, 1 is all of it.
#[derive(Resource, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Resource, Default)]
pub struct DisplayCurve
{
    /// How much of the filmic curve is mixed in, 0 to 1.
    pub mood:          f32,
    /// Stops of exposure the filmic curve gets, so its middle tones sit
    /// where the plain ones do.
    pub mood_exposure: f32,
    /// Hand the light on as it is, with no curve: for a game that draws
    /// more into the picture afterwards and shows the whole of it through
    /// the curve itself, at the end. The bloom then works on the light
    /// before a screen's white has cut it.
    pub handed_on:     bool,
}

impl Default for DisplayCurve
{
    fn default() -> Self
    {
        Self {
            mood:          0.4,
            mood_exposure: 0.67,
            handed_on:     false,
        }
    }
}

impl DisplayCurve
{
    /// The brightness, of a color's brightest channel, where the rolloff
    /// starts. Where it starts changes little: what shows is whether there
    /// is a rolloff at all, so it is no setting.
    pub const KNEE: f32 = 0.7;

    /// The curve as the shader reads it: the knee, a spare, mood, and the
    /// filmic curve's exposure as a factor. Handed on, the knee is past any
    /// light there is and there is no mood, so the shader changes nothing.
    pub fn packed(&self) -> Vec4
    {
        if self.handed_on {
            return Vec4::new(1.0e32, 0.0, 0.0, 1.0);
        }
        Vec4::new(
            Self::KNEE,
            0.0,
            self.mood.clamp(0.0, 1.0),
            2.0_f32.powf(self.mood_exposure),
        )
    }
}

impl DisplayCurve
{
    /// A color of the lit world as the screen shows it, for a test, a drawing
    /// of the curve, or a judgment made without the game running.
    ///
    /// A second writing of the curve: the one that draws the picture is
    /// `display` in `gi_post_processing.wesl`, with its `shoulder` and
    /// `filmic`, and nothing checks the two against each other. A change to
    /// one is a change to both.
    pub fn shown(&self, color: Vec3) -> Vec3
    {
        if self.handed_on {
            return color;
        }
        let plain = Self::shoulder(color);
        let mood = self.mood.clamp(0.0, 1.0);
        if mood <= 0.0 {
            return plain;
        }
        plain.lerp(Self::filmic(color * 2.0_f32.powf(self.mood_exposure)), mood)
    }

    /// A color past the knee rolled off to white, each channel alone.
    fn shoulder(color: Vec3) -> Vec3
    {
        let span = 1.0 - Self::KNEE;
        let roll = |channel: f32| {
            if channel <= Self::KNEE {
                channel
            } else {
                Self::KNEE + span * (1.0 - (-(channel - Self::KNEE) / span).exp())
            }
        };
        Vec3::new(roll(color.x), roll(color.y), roll(color.z))
    }

    /// The fitted ACES curve (Stephen Hill's fit, as Bevy's `AcesFitted`).
    fn filmic(color: Vec3) -> Vec3
    {
        let to_curve = Mat3::from_cols(
            Vec3::new(0.59719, 0.07600, 0.02840),
            Vec3::new(0.35458, 0.90834, 0.13383),
            Vec3::new(0.04823, 0.01566, 0.83777),
        );
        let from_curve = Mat3::from_cols(
            Vec3::new(1.60475, -0.10208, -0.00327),
            Vec3::new(-0.53108, 1.10813, -0.07276),
            Vec3::new(-0.07367, -0.00605, 1.07602),
        );
        let v = to_curve * color;
        let fitted =
            (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
        (from_curve * fitted).clamp(Vec3::ZERO, Vec3::ONE)
    }
}

/// Keeps the composite's material on the [`DisplayCurve`]: after a change of
/// the curve, and after the material was made anew (a resize).
pub fn system_apply_display_curve(
    curve: Res<DisplayCurve>,
    fog: Res<LightFog>,
    mut materials: ResMut<Assets<PostProcessingMaterial>>,
)
{
    let (curve, fog) = (curve.packed(), fog.packed());
    let id = POST_PROCESSING_MATERIAL.id();
    if materials
        .get(id)
        .is_none_or(|material| material.curve == curve && material.fog == fog)
    {
        return;
    }
    if let Some(mut material) = materials.get_mut(id) {
        material.curve = curve;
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
            curve:            DisplayCurve::default().packed(),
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

    fn plain() -> DisplayCurve
    {
        DisplayCurve {
            mood: 0.0,
            ..default()
        }
    }

    #[test]
    fn a_color_under_the_knee_is_shown_as_it_is()
    {
        for color in [Vec3::ZERO, Vec3::splat(0.2), Vec3::new(0.7, 0.3, 0.1)] {
            assert_eq!(plain().shown(color), color);
        }
    }

    #[test]
    fn a_color_past_the_knee_rolls_off_to_white()
    {
        let curve = plain();
        let mut last = curve.shown(Vec3::splat(DisplayCurve::KNEE)).x;
        for light in [0.8, 1.0, 1.5, 2.0, 4.0] {
            let shown = curve.shown(Vec3::splat(light)).x;
            assert!(
                shown > last,
                "light {light} shows no brighter than less light"
            );
            assert!(shown < 1.0, "light {light} shows as white");
            last = shown;
        }
        // Light as drawn is no longer cut at white: it has room over it.
        assert!(curve.shown(Vec3::ONE).x < 0.9);
        for light in [8.0, 32.0, 1000.0] {
            let shown = curve.shown(Vec3::splat(light)).x;
            assert!(shown >= last && shown <= 1.0);
            last = shown;
        }
    }

    #[test]
    fn each_channel_rolls_off_alone()
    {
        let curve = plain();
        // A Crystal's light, far past white in blue and green and low in red,
        // shows cyan: the red is as it came.
        let crystal = curve.shown(Vec3::new(0.3, 3.0, 8.0));
        assert_eq!(crystal.x, 0.3);
        assert!(crystal.y > 0.99 && crystal.z > 0.99);
        // A warm light keeps its order of channels as it goes to white, and
        // is whiter the hotter it is.
        let warm = |light: f32| curve.shown(Vec3::new(1.0, 0.74, 0.52) * light);
        let (dim, hot) = (warm(1.0), warm(6.0));
        assert!(dim.x > dim.y && dim.y > dim.z);
        assert!(hot.z > dim.z && hot.z > 0.98);
    }

    #[test]
    fn a_curve_handed_on_changes_no_light()
    {
        let handed_on = DisplayCurve {
            handed_on: true,
            ..default()
        };
        for light in [0.0, 0.3, 0.9, 6.0, 26.0] {
            assert_eq!(handed_on.shown(Vec3::splat(light)), Vec3::splat(light));
        }
        // What the shader reads: no channel is past the knee, and no mood.
        let packed = handed_on.packed();
        assert!(packed.x > 1.0e30);
        assert_eq!(packed.z, 0.0);
    }

    #[test]
    fn mood_deepens_the_dark_end_and_leaves_the_middle()
    {
        let all = DisplayCurve {
            mood: 1.0,
            ..default()
        };
        let dark = Vec3::splat(0.005);
        assert!(all.shown(dark).x < 0.5 * dark.x);
        let half = DisplayCurve {
            mood: 0.5,
            ..default()
        };
        assert!(half.shown(dark).x > all.shown(dark).x);
        assert!(half.shown(dark).x < dark.x);
        // The exposure is there so a middle tone stays about where it was.
        let middle = Vec3::splat(0.12);
        assert!((all.shown(middle).x - middle.x).abs() < 0.03);
    }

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
