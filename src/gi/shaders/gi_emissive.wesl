// An emissive thing (`gi/emissive.rs`): drawn into the floor picture divided
// by the light at its place, so the composite's multiply by that light gives
// back what was drawn.

import bevy_sprite_render::mesh2d::view_bindings::view;
import bevy_sprite_render::mesh2d::vertex_output::VertexOutput;

struct Emissive {
    // What it shows, linear, and how much it covers.
    glow:  vec4<f32>,
    // x: 0 a rectangle with a hard edge, 1 a round glow that fades out.
    shape: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> emissive: Emissive;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var light_texture:     texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var light_sampler:     sampler;

// `EMISSIVE_LIGHT_FLOOR`.
const LIGHT_FLOOR: f32 = 1.0 / 4096.0;
// The most a sixteen-bit picture holds, about.
const MOST: f32 = 60000.0;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    // The same place in the light picture as the composite reads for this
    // pixel.
    let uv = (in.position.xy - view.viewport.xy) / view.viewport.zw;
    let light = max(textureSample(light_texture, light_sampler, uv).xyz, vec3<f32>(LIGHT_FLOOR));

    let from_middle = length(in.uv - vec2<f32>(0.5)) * 2.0;
    let fades = pow(clamp(1.0 - from_middle, 0.0, 1.0), 2.0);
    let covers = emissive.glow.a * mix(1.0, fades, emissive.shape.x);

    return vec4<f32>(min(emissive.glow.rgb / light, vec3<f32>(MOST)), covers);
}
