use std::f64::consts::PI;

use bevy::camera::RenderTarget;
use bevy::prelude::*;
use bevy::window::WindowResolution;
use bevy_inspector_egui::bevy_egui::EguiPlugin;
use bevy_inspector_egui::quick::*;
use bevy_magic_light_2d::prelude::*;

// 1024px window / 16 world units = 64 px per world unit
const S: f32 = 1.0 / 64.0;

#[derive(Debug, Component)]
struct Mover;

fn main()
{
    // Basic setup.
    App::new()
        .insert_resource(ClearColor(Color::srgba_u8(255, 255, 255, 255)))
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    resolution: WindowResolution::new(1024, 1024),
                    title: "Bevy Magic Light 2D: World Scale Example".into(),
                    resizable: false,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            BevyMagicLight2DPlugin,
            EguiPlugin::default(),
            ResourceInspectorPlugin::<BevyMagicLight2DSettings>::new(),
        ))
        .register_type::<BevyMagicLight2DSettings>()
        .register_type::<LightPassParams>()
        .add_systems(Startup, setup.after(setup_post_processing_camera))
        .add_systems(Update, system_move_camera)
        .add_systems(Update, move_collider)
        .insert_resource(BevyMagicLight2DSettings {
            light_pass_params: LightPassParams {
                reservoir_size: 8,
                smooth_kernel_size: (3, 3),
                direct_light_contrib: 0.5,
                indirect_light_contrib: 0.5,
                ..default()
            },
            ..default()
        })
        .run();
}

fn setup(mut commands: Commands, camera_targets: Res<CameraTargets>)
{
    let mut occluders = vec![];
    let occluder_entity = commands
        .spawn((
            Transform::default(),
            Visibility::default(),
            LightOccluder2D {
                h_size: Vec2::new(80.0 * S, 40.0 * S),
                ..default()
            },
            Mover,
        ))
        .id();

    occluders.push(occluder_entity);

    commands
        .spawn((Visibility::default(), Transform::default()))
        .insert(Name::new("occluders"))
        .add_children(&occluders);

    // Add lights.
    let mut lights = vec![];
    {
        let spawn_light = |cmd: &mut Commands,
                           x: f32,
                           y: f32,
                           name: &'static str,
                           light_source: OmniLightSource2D| {
            return cmd
                .spawn(Name::new(name))
                .insert(light_source)
                .insert((
                    Visibility::default(),
                    Transform::from_translation(Vec3::new(x, y, 0.0)),
                ))
                .id();
        };

        lights.push(spawn_light(
            &mut commands,
            -512. * S,
            -512. * S,
            "left",
            OmniLightSource2D {
                intensity: 19.4,
                color: Color::srgb_u8(255, 255, 0),
                reach: 1580.0 * S,
                half_at: 31.6 * S,
                ..default()
            },
        ));
        lights.push(spawn_light(
            &mut commands,
            512. * S,
            -512. * S,
            "right",
            OmniLightSource2D {
                intensity: 19.4,
                color: Color::srgb_u8(0, 255, 255),
                reach: 1580.0 * S,
                half_at: 31.6 * S,
                ..default()
            },
        ));
    }
    commands
        .spawn((Transform::default(), Visibility::default()))
        .insert(Name::new("lights"))
        .add_children(&lights);

    commands.spawn((
        Camera2d,
        Camera::default(),
        RenderTarget::Image(camera_targets.floor_target.clone().into()),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::AutoMin {
                min_width:  16.0,
                min_height: 10.0,
            },
            ..OrthographicProjection::default_2d()
        }),
        Name::new("main_camera"),
        FloorCamera,
    ));
}

fn system_move_camera(
    mut camera_target: Local<Vec3>,
    mut query_camera: Query<&mut Transform>,
    keyboard: Res<ButtonInput<KeyCode>>,
)
{
    if let Ok(mut camera_transform) = query_camera.single_mut() {
        let speed = 10.0 * S;

        if keyboard.pressed(KeyCode::KeyW) {
            camera_target.y += speed;
        }
        if keyboard.pressed(KeyCode::KeyS) {
            camera_target.y -= speed;
        }
        if keyboard.pressed(KeyCode::KeyA) {
            camera_target.x -= speed;
        }
        if keyboard.pressed(KeyCode::KeyD) {
            camera_target.x += speed;
        }

        // Smooth camera.
        let blend_ratio = 0.18;
        let movement = (*camera_target - camera_transform.translation) * blend_ratio;
        camera_transform.translation.x += movement.x;
        camera_transform.translation.y += movement.y;
    }
}

fn move_collider(mut query_mover: Query<&mut Transform, With<Mover>>, time: Res<Time>)
{
    let radius = 100. * S;
    let cycle_secs = 5.;
    let elapsed = time.elapsed().as_secs_f64();
    let curr_time = elapsed % cycle_secs;
    let theta = (curr_time / cycle_secs) * 2. * PI;

    if let Ok(mut transform) = query_mover.single_mut() {
        transform.translation.x = radius * theta.cos() as f32;
        transform.translation.y = radius * theta.sin() as f32;
        transform.rotation = Quat::from_rotation_z(theta as f32);
    }
}
