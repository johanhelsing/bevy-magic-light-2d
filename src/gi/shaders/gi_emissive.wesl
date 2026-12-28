// An emissive thing (`gi/emissive.rs`): drawn into the floor picture divided
// by the light at its place, so the composite's multiply by that light gives
// back what was drawn.

import bevy_sprite_render::mesh2d::view_bindings::view;
import bevy_sprite_render::mesh2d::vertex_output::VertexOutput;

struct Emissive {
    // What it shows, linear, and how much it covers.
    glow:       vec4<f32>,
    // x: 0 a rectangle with a hard edge, 1 a round glow that fades out.
    // y: 1 covers wherever it is drawn, 0 only as far as its heart reaches.
    // z: 1 mirrors the image left to right. w: how hot its lightest paint is.
    shape:      vec4<f32>,
    // The heart: its middle (0 to 1 across and down), its reach as a share
    // of the rectangle, its brightness.
    heart:      vec4<f32>,
    heart_glow: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> emissive: Emissive;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var light_texture:     texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var light_sampler:     sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var image_texture:     texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var image_sampler:     sampler;

// `EMISSIVE_LIGHT_FLOOR`.
const LIGHT_FLOOR: f32 = 1.0 / 4096.0;
// The most a sixteen-bit picture holds, about.
const MOST: f32 = 60000.0;
const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    // The same place in the light picture as the composite reads for this
    // pixel.
    let uv = (in.position.xy - view.viewport.xy) / view.viewport.zw;
    let light = max(textureSample(light_texture, light_sampler, uv).xyz, vec3<f32>(LIGHT_FLOOR));

    let at = vec2<f32>(mix(in.uv.x, 1.0 - in.uv.x, emissive.shape.z), in.uv.y);
    let paint = textureSample(image_texture, image_sampler, at);

    let from_middle = length(in.uv - vec2<f32>(0.5)) * 2.0;
    let fades = pow(clamp(1.0 - from_middle, 0.0, 1.0), 2.0);

    // The heart is seen through the drawing: brightest on its light paint.
    let off = (at - emissive.heart.xy) / max(emissive.heart.z, 0.0001);
    let reach = exp(-dot(off, off));
    let through = 0.35 + 0.65 * dot(paint.rgb, LUMA);
    let heart = emissive.heart_glow.rgb * emissive.heart.w * through;

    let covers_all = emissive.shape.y;
    // Its lightest paint is hot: past white, whatever its color.
    let hot = vec3<f32>(pow(dot(paint.rgb, LUMA), 3.0)) * emissive.shape.w;
    let shown = (paint.rgb * emissive.glow.rgb + hot) * covers_all + heart * mix(1.0, reach, covers_all);
    let covers = emissive.glow.a * paint.a * mix(1.0, fades, emissive.shape.x) * mix(reach, 1.0, covers_all);

    return vec4<f32>(min(shown / light, vec3<f32>(MOST)), clamp(covers, 0.0, 1.0));
}
