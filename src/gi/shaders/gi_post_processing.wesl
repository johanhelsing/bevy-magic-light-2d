import bevy_sprite_render::mesh2d::view_bindings::view;
import bevy_sprite_render::mesh2d::vertex_output::VertexOutput;

fn coords_to_viewport_uv(position: vec2<f32>, viewport: vec4<f32>) -> vec2<f32> {
    return (position - viewport.xy) / viewport.zw;
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var in_floor_texture:              texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var in_floor_sampler:              sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var in_walls_texture:              texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var in_walls_sampler:              sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var in_objects_texture:            texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(5) var in_objects_sampler:            sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(6) var in_irradiance_texture:         texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(7) var in_irradiance_texture_sampler: sampler;
// The display curve: knee, nothing, mood, the filmic curve's exposure factor.
@group(constants::MATERIAL_BIND_GROUP) @binding(8) var<uniform> in_curve:              vec4<f32>;

// The light fog: density, the light that makes none, how much is drawn over
// the play.
@group(constants::MATERIAL_BIND_GROUP) @binding(9) var<uniform> in_fog:                vec4<f32>;
// What lies far behind the play.
@group(constants::MATERIAL_BIND_GROUP) @binding(10) var in_far_texture:               texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(11) var in_far_sampler:               sampler;

// A number from 0 to 1 that differs from pixel to pixel, to break up the
// bands a dark gradient has on a screen of 8 bits.
fn grain(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// A color past the knee rolls off to white, each channel alone: one past the
// knee bends up to 1.0, one under it is as it came. So a hue is kept until
// its brightest channel is near white and then shifts as the others catch up,
// a warm light through yellow and a Crystal's blue through cyan, and what is
// bright in every channel is white.
fn shoulder(color: vec3<f32>, knee: f32) -> vec3<f32> {
    let span   = 1.0 - knee;
    let over   = max(color - vec3<f32>(knee), vec3<f32>(0.0));
    let rolled = vec3<f32>(knee) + span * (vec3<f32>(1.0) - exp(-over / span));
    return select(color, rolled, color > vec3<f32>(knee));
}

// The fitted ACES curve (Stephen Hill's fit, as Bevy's `AcesFitted`).
fn filmic(color: vec3<f32>) -> vec3<f32> {
    let to_curve = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777),
    );
    let from_curve = mat3x3<f32>(
        vec3<f32>( 1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108,  1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605,  1.07602),
    );
    let v = to_curve * color;
    let fitted = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
    return clamp(from_curve * fitted, vec3<f32>(0.0), vec3<f32>(1.0));
}

// The lit world's linear light as the screen shows it. Written a second time
// in Rust, as `DisplayCurve::shown` in `compositing.rs`, which the tests
// read: a change to `shoulder`, `filmic` or this is a change there too.
fn display(color: vec3<f32>) -> vec3<f32> {
    let plain = shoulder(color, in_curve.x);
    if (in_curve.z <= 0.0) {
        return plain;
    }
    return mix(plain, filmic(color * in_curve.w), in_curve.z);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let position = in.position;
    let uv = coords_to_viewport_uv(position.xy, view.viewport);

    // Read diffuse textures.
    let in_floor_diffuse   = textureSample(in_floor_texture,   in_floor_sampler, uv);
    let in_walls_diffuse   = textureSample(in_walls_texture,   in_walls_sampler, uv);
    let in_objects_diffuse = textureSample(in_objects_texture, in_objects_sampler, uv);

    let in_far_diffuse     = textureSample(in_far_texture,     in_far_sampler, uv);

    let in_irradiance = textureSample(in_irradiance_texture, in_irradiance_texture_sampler, uv).xyz;

    // Calculate object irradiance.
    // TODO: parametrize this filter.
    // TODO: we don't really need to do this per pixel.
    var object_irradiance = in_irradiance;
    let k_size = 3;
    let k_width = 28;

    for (var i = -k_size; i <= k_size; i++) {
        for (var j = -k_size; j < 0; j++) {

            let offset = vec2<f32>(f32(i * k_width), f32(j * k_width));
            let irradiance_uv = coords_to_viewport_uv(position.xy - offset, view.viewport);

            let sample_irradiance = textureSample(
                in_irradiance_texture,
                in_irradiance_texture_sampler,
                irradiance_uv
            ).xyz;

            // TODO: Might also need a visibility check here.
            if any(irradiance_uv < vec2<f32>(0.0)) || any(irradiance_uv > vec2<f32>(1.0)) {
                continue;
            }

            object_irradiance = max(object_irradiance, sample_irradiance);
        }
    }

    // Irradiance is linear light, 1.0 shows a sprite as drawn. Nothing is
    // encoded here: the camera is HDR and Bevy writes sRGB at the end.
    let final_floor   = in_floor_diffuse.xyz   * in_irradiance;
    let final_walls   = in_walls_diffuse.xyz   * in_irradiance;
    let final_objects = in_objects_diffuse.xyz * object_irradiance;

    // Composite layers. Alpha tracks whether any geometry is present,
    // so areas with no content are transparent (stars show through).
    let has_geometry = max(in_floor_diffuse.a, max(in_walls_diffuse.a, in_objects_diffuse.a));

    var out = vec4<f32>(final_floor, has_geometry);
        out = vec4<f32>(mix(out.xyz, final_walls.xyz, in_walls_diffuse.w), has_geometry);
        out = vec4<f32>(mix(out.xyz, final_objects.xyz, in_objects_diffuse.w), has_geometry);

    // What is far behind goes under the play, lit as the play is.
    let far   = in_far_diffuse.a;
    let drawn = has_geometry + far - has_geometry * far;
    var color = out.xyz;
    if (drawn > 0.0) {
        let final_far = in_far_diffuse.xyz * in_irradiance;
        color = (final_far * far * (1.0 - has_geometry) + out.xyz * has_geometry) / drawn;
    }

    // The fog is the light here over its floor, times the density. It hangs
    // where the play is: all of it lies in front of empty space and of what
    // is far behind, a share of it over the play. It hides what is behind it
    // as far as it is bright.
    let fog_light = max(in_irradiance - vec3<f32>(in_fog.y), vec3<f32>(0.0)) * in_fog.x;
    let fog       = fog_light * mix(1.0, in_fog.z, has_geometry);
    let veil      = clamp(max(fog.r, max(fog.g, fog.b)), 0.0, 0.9);
    let alpha     = drawn + veil - drawn * veil;
    if (alpha <= 0.0) {
        return vec4<f32>(0.0);
    }
    let lit   = (color * drawn + fog) / alpha;
    let shown = display(lit) + (grain(position.xy) - 0.5) / 255.0 * step(0.0001, in_fog.x);
    return vec4<f32>(shown, alpha);
}
