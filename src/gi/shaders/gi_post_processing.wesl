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
// The light fog: density, the light that makes none, how much is drawn over
// the play.
@group(constants::MATERIAL_BIND_GROUP) @binding(8) var<uniform> in_fog:                vec4<f32>;
// What lies far behind the play.
@group(constants::MATERIAL_BIND_GROUP) @binding(9) var in_far_texture:                texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(10) var in_far_sampler:               sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let position = in.position;
    let uv = coords_to_viewport_uv(position.xy, view.viewport);

    // Read diffuse textures.
    // The floor picture has no ceiling, and what is drawn into it added (a
    // lamp's glow, a hot rim) adds its coverage too: cut at 1, as a picture
    // of 8 bits cut it, or the blend below takes the background away.
    let floor_as_drawn     = textureSample(in_floor_texture,   in_floor_sampler, uv);
    let in_floor_diffuse   = vec4<f32>(floor_as_drawn.xyz, clamp(floor_as_drawn.w, 0.0, 1.0));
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

    // Irradiance is linear light, 1.0 shows a sprite as drawn, and it has no
    // ceiling. Nothing is encoded or bent to a screen's white here: the
    // camera is HDR, its bloom works on the light as it is, and a game rolls
    // off what is past white, and dithers, in a pass of its own at the end.
    // The floor is lit by no less than `EMISSIVE_LIGHT_FLOOR`
    // (`gi/emissive.rs`): an emissive thing in it was divided by this same
    // light, so the two cancel in the dark too.
    let final_floor   = in_floor_diffuse.xyz   * max(in_irradiance, vec3<f32>(1.0 / 4096.0));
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
    return vec4<f32>((color * drawn + fog) / alpha, alpha);
}
