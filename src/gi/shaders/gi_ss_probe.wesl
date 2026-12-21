// This shader runs from an asset path, not its embedded one, so it can
// import the custom shape module (`gi/custom_sdf.rs`) for a sky shade's
// shape: its imports name the crate in full, and `package::` is the asset
// root.
import bevy_magic_light_2d::gi::shaders::gi_types::{LightPassParams, ProbeDataBuffer, SkyShade, SkyShadeBuffer, SkyGridBuffer, LightSourceBuffer};
import bevy_magic_light_2d::gi::shaders::gi_camera::{CameraParams, world_to_sdf_uv, bilinear_sample_rgba, screen_to_world, world_to_ndc, ndc_to_screen, bilinear_sample_r, sdf_interior, sdf_through, probe_jitter_offset_world};
import bevy_magic_light_2d::gi::shaders::gi_attenuation::light_falloff;
import bevy_magic_light_2d::gi::shaders::gi_halton::hammersley2d;
import bevy_magic_light_2d::gi::shaders::gi_math::quat_mul;
import bevy_magic_light_2d::gi::shaders::gi_raymarch::{raymarch_primary, lit_from, interior_fade, exit_toward};
import package::bevy_magic_light_2d::custom_sdf::custom_sdf;

@group(0) @binding(0) var<uniform> camera_params:         CameraParams;
@group(0) @binding(1) var<uniform> cfg:                   LightPassParams;
@group(0) @binding(2) var<storage> probes:                ProbeDataBuffer;
@group(0) @binding(3) var<storage> sky_shades_buffer:     SkyShadeBuffer;
@group(0) @binding(4) var<storage> lights_source_buffer:  LightSourceBuffer;
@group(0) @binding(5) var          sdf_in:                texture_2d<f32>;
@group(0) @binding(6) var          sdf_in_sampler:        sampler;
@group(0) @binding(7) var          ss_probe_out:          texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var<storage> sky_grid_buffer:       SkyGridBuffer;


// How front-loaded a shade's fade is: the power in `shade_ramp`. Tuned by
// eye on a planetoid's cave (2026-11-11), where the dark is the point and a
// headlight is how you see: "inside" reads a meter or two past the mouth.
const SHADE_BEND: f32 = 2.4;

// How much of its strength a shade has `depth` meters in from its outline:
// an ease-out, so most of the dark comes early and it settles into the full
// strength at the fade with no crease. At a fade of 0 the edge is hard.
fn shade_ramp(depth: f32, fade: f32) -> f32 {
    if (fade <= 0.0) {
        return 1.0;
    }
    let t = clamp(depth / fade, 0.0, 1.0);
    return 1.0 - pow(1.0 - t, SHADE_BEND);
}

// The share of the sky a shade with a grid leaves at corner `at` of it
// (`grid_size + 1` corners each way, in rows from the bottom left): by how
// far the sky has come to reach the corner, through the ramp a shade takes
// its strength by.
fn grid_corner(shade: SkyShade, at: vec2<u32>) -> f32 {
    let walked = sky_grid_buffer.data[shade.grid_at + at.y * (shade.grid_size.x + 1u) + at.x];
    if (walked <= 0.0) {
        return 1.0;
    }
    return 1.0 - shade.strength * shade_ramp(walked, shade.fade);
}

// The share of the sky a shade with a grid leaves at `local`, inside its
// box (`SkyShadeGrid2D`): between the shares at the four corners of the
// cell it is in. The corners' shares are blended, not their distances: a
// wall's cell, whole sky on one face and none on the other, then goes
// evenly from lit to dark across its thickness, where the ramp over a
// blended distance would leave it dark but for a rim.
fn grid_share(shade: SkyShade, local: vec2<f32>) -> f32 {
    let size = vec2<f32>(shade.grid_size);
    let at   = clamp((local + shade.h_extent) / (2.0 * shade.h_extent) * size, vec2<f32>(0.0), size);
    let cell = min(vec2<u32>(floor(at)), shade.grid_size - vec2<u32>(1u));
    let t    = at - vec2<f32>(cell);
    let low  = mix(grid_corner(shade, cell), grid_corner(shade, cell + vec2<u32>(1u, 0u)), t.x);
    let high = mix(grid_corner(shade, cell + vec2<u32>(0u, 1u)), grid_corner(shade, cell + vec2<u32>(1u, 1u)), t.x);
    return mix(low, high, t.y);
}

// How near an edge the sky a grid gives is not taken as it stands, in
// pixels (`sky_share`, and where the probe asks it).
const SKY_SKIN_PIXELS: f32 = 3.0;

// The share of the skylight that reaches `p`: each shade takes its strength
// deep inside, fading in from its outline over its fade, or from where its
// grid says the sky is whole, and the strongest counts (`SkyShade2D`).
//
// `skin` is above 0 for a point inside an occluder. A shade with a grid
// then gives it the least sky its grid has within that of the point: a
// thin dark skin on what is solid, toward the darker place it stands by.
// What is solid is smoothed with whatever solid thing touches it, a
// platform that meets a wall, and without the skin the wall's sky is drawn
// onto the platform's end.
fn sky_share(p: vec2<f32>, skin: f32) -> f32 {
    var share = 1.0;
    for (var i = 0u; i < sky_shades_buffer.count; i++) {
        let shade = sky_shades_buffer.data[i];
        let local = quat_mul(shade.rotation, vec3<f32>(p - shade.center, 0.0)).xy;
        if (shade.grid_size.x != 0u) {
            if (all(abs(local) < shade.h_extent)) {
                share = min(share, grid_share(shade, local));
                if (skin > 0.0) {
                    for (var corner = 0u; corner < 4u; corner++) {
                        let toward = vec2<f32>(f32(corner & 1u), f32(corner >> 1u)) * 2.0 - 1.0;
                        share = min(share, grid_share(shade, local + toward * skin));
                    }
                }
            }
            continue;
        }
        var d: f32;
        if (shade.kind != 0u) {
            // The shape lies inside its disc; outside it nothing is shaded,
            // and the shape is not evaluated.
            if (length(local) >= shade.h_extent.x) {
                continue;
            }
            d = custom_sdf(local, shade.kind, shade.params_a, shade.params_b);
        } else {
            let q = abs(local) - (shade.h_extent - vec2<f32>(shade.radius));
            d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - shade.radius;
        }
        if (d >= 0.0) {
            continue;
        }
        share = min(share, 1.0 - shade.strength * shade_ramp(-d, shade.fade));
    }
    return max(share, 0.0);
}

// The probe's tile of the screen-space cache for this frame.
fn store_probe(tile_xy: vec2<i32>, frame_index: i32, halton_jitter: vec2<f32>, irradiance: vec3<f32>) {
    let atlas_row  = frame_index / cfg.probe_size;
    let atlas_col  = frame_index % cfg.probe_size;
    let out_atlas_tile_offset = vec2<i32>(
        cfg.probe_atlas_cols * atlas_col,
        cfg.probe_atlas_rows * atlas_row,
    );
    let out_atlas_tile_pose = out_atlas_tile_offset + tile_xy;
    let out_halton_jitter   = pack2x16float(halton_jitter);
    textureStore(ss_probe_out, out_atlas_tile_pose, vec4<f32>(irradiance, bitcast<f32>(out_halton_jitter)));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let tile_xy      = vec2<i32>(invocation_id.xy);

    // Screen-space position of the probe.
    let reservoir_size           = i32(cfg.reservoir_size);
    let probe_size_f32           = f32(cfg.probe_size);
    let frames_max               = cfg.probe_size * cfg.probe_size;
    let frame_index              = cfg.frame_counter % reservoir_size;
    let halton_jitter            = hammersley2d(frame_index, reservoir_size);
    let probe_tile_origin_screen = tile_xy * cfg.probe_size;

    // Get current frame.
    let probe_offset_world  = probe_jitter_offset_world(halton_jitter, probe_size_f32, camera_params.pixel_world_size);
    let probe_center_world_unbiased = screen_to_world(
                                              probe_tile_origin_screen,
                                              camera_params.screen_size,
                                              camera_params.inverse_view_proj,
                                              camera_params.screen_size_inv,
                                          );
    // A probe is a cell of the screen, and each frame it is taken at
    // another place in it. It is taken on its middle's side of an
    // occluder's edge: a place across the edge is passed over for the
    // middle. Taken across it, a cell in a room would hold some of what is
    // inside the room's wall, the sky a shade's grid puts there and a
    // lamp's light going through it, and the filter, which keeps a wall's
    // light out of the room, could not tell.
    let jittered = probe_center_world_unbiased + probe_offset_world;
    let jittered_sdf = bilinear_sample_r(sdf_in, sdf_in_sampler,
        world_to_sdf_uv(jittered, camera_params.view_proj, camera_params.inv_sdf_scale));
    let cell_middle = screen_to_world(
        probe_tile_origin_screen + vec2<i32>(cfg.probe_size / 2),
        camera_params.screen_size,
        camera_params.inverse_view_proj,
        camera_params.screen_size_inv,
    );
    let middle_sdf = bilinear_sample_r(sdf_in, sdf_in_sampler,
        world_to_sdf_uv(cell_middle, camera_params.view_proj, camera_params.inv_sdf_scale));
    let across = (jittered_sdf < 0.0) != (middle_sdf < 0.0);
    let probe_center_world = select(jittered, cell_middle, across);

    let probe_ndc    = world_to_ndc(probe_center_world, camera_params.view_proj);
    let probe_screen = ndc_to_screen(probe_ndc, camera_params.screen_size);

    // A probe inside an occluder is lit by each light through the occluder
    // toward that light, faded by how far it crosses inside, as the occluder
    // says; one on the boundary band outside marches from itself pushed out,
    // so the face it is on is lit and the far side of an occluder is not lit
    // through it. The skylight it keeps either way, as before.
    let probe_uv  = world_to_sdf_uv(probe_center_world, camera_params.view_proj, camera_params.inv_sdf_scale);
    let probe_sdf = select(jittered_sdf, middle_sdf, across);
    var sky_at  = probe_center_world;
    let sky_sdf = probe_sdf;
    // In the open and nearer an edge than the skin, it is the sky that far
    // out from the edge: the edge the lighting has and the edge a shade's
    // grid has are a pixel or two apart.
    let skin = SKY_SKIN_PIXELS * camera_params.pixel_world_size.x;
    if (sky_sdf >= 0.0 && sky_sdf < skin) {
        let h  = camera_params.pixel_world_size.x;
        let dx = bilinear_sample_r(sdf_in, sdf_in_sampler,
            world_to_sdf_uv(sky_at + vec2<f32>(h, 0.0), camera_params.view_proj, camera_params.inv_sdf_scale)) - sky_sdf;
        let dy = bilinear_sample_r(sdf_in, sdf_in_sampler,
            world_to_sdf_uv(sky_at + vec2<f32>(0.0, h), camera_params.view_proj, camera_params.inv_sdf_scale)) - sky_sdf;
        let grad = vec2<f32>(dx, dy);
        if (length(grad) > 0.0) {
            sky_at += normalize(grad) * (skin - sky_sdf);
        }
    }
    let skylight = cfg.skylight_color * sky_share(sky_at, select(0.0, skin, sky_sdf < 0.0));
    var probe_irradiance = vec3<f32>(skylight);
    let interior  = sdf_interior(sdf_in, sdf_in_sampler, probe_uv);
    let fade      = interior_fade(probe_sdf, interior);
    let is_inside = probe_sdf < 0.0;
    let through   = sdf_through(sdf_in, sdf_in_sampler, probe_uv) > 0.5;
    // Inside a cave, the skylight is all there is: no push, no march.
    if (fade <= 0.0) {
        store_probe(tile_xy, frame_index, halton_jitter, probe_irradiance);
        return;
    }
    let lit_at    = lit_from(probe_center_world, probe_sdf, sdf_in, sdf_in_sampler, camera_params).at;
    // A probe inside an occluder is lit as the surface it was pushed out
    // to, which faces the way it was pushed. Each lamp lights it by the
    // cosine between that and the way to the lamp, so a lamp skimming a
    // surface lights it little. A march along a surface runs out of steps
    // a meter or so out; with the cosine, that is where the surface is
    // already dark, not a hard edge in its light.
    let pushed    = lit_at - probe_center_world;
    let faces     = is_inside && !through && dot(pushed, pushed) > 0.0;
    let normal    = select(vec2<f32>(0.0), normalize(pushed), faces);

    // Compute direct irradiance from lights in the current frame.
    // Probes inside occluders will have all marches fail naturally, so no
    // explicit SDF gate is needed — and avoiding the hard dist > 0 threshold
    // prevents boundary probes from flickering between skylight-only and
    // skylight+lights as the occluder moves through the probe grid.
    for (var i: i32 = 0; i < i32(lights_source_buffer.count); i++) {

        let light = lights_source_buffer.data[i];

        // Past its reach a lamp lights nothing: no cone, no march.
        let to_light = probe_center_world - light.center;
        let dist     = length(to_light);
        let att      = light_falloff(dist, light.reach, light.power, light.tail);
        if (att <= 0.0) {
            continue;
        }

        // Cone (spotlight) shaping. Computed before the raymarch so a narrow
        // cone skips the expensive 32-step march for every probe outside it.
        let to_probe = normalize(to_light);
        // Linear ramp from 0 at the outer rim (cone_cos) to 1 at the inner edge
        // (cone_cos_inner). The epsilon guard keeps a hard rim (the two equal)
        // well-defined.
        //
        // An inner edge at PI (cone_cos_inner = cos(PI) = -1, any omni light)
        // has every direction inside it, so the ramp is skipped. Running it
        // would put a rim straight behind cone_dir, where the cosine is flat:
        // the 1e-4 epsilon there spans 0.8 degrees, a thin dark streak behind
        // the light.
        var cone = 1.0;
        if (light.cone_cos_inner > -1.0) {
            let cone_denom = max(light.cone_cos_inner - light.cone_cos, 1e-4);
            cone = clamp((dot(to_probe, light.cone_dir) - light.cone_cos) / cone_denom, 0.0, 1.0);
        }

        // Near-field fade: mute the light near its apex, where each probe spans a
        // large angle and the cone gradient aliases worst. Radius is in world
        // units (fixed physical size, independent of zoom). cone_near_fade = 0
        // leaves the light unchanged (full circle / omni unaffected).
        cone *= smoothstep(0.0, max(light.cone_near_fade, 1e-6), dist);

        if (cone <= 0.0) {
            continue;
        }

        // Lit through the occluder toward this lamp, or as the nearest point
        // of its surface is (`LightOccluder2D::lit_through`).
        var march_from = lit_at;
        var light_fade = fade;
        if (faces) {
            light_fade *= max(dot(normal, normalize(light.center - lit_at)), 0.0);
            if (light_fade <= 0.0) {
                continue;
            }
        }
        if (is_inside && through) {
            let exit = exit_toward(probe_center_world, light.center, sdf_in, sdf_in_sampler, camera_params);
            march_from = exit.xy;
            light_fade = interior_fade(-exit.z, interior);
        }

        // What the lamp adds here unshadowed. A lamp that adds too little
        // to show is not marched toward (`LightPassParams::least_light`):
        // the march is most of what a probe costs, and a far lamp's is the
        // longest.
        let lit = light.color * att * light.intensity * cone * light_fade;
        if (max(abs(lit.x), max(abs(lit.y), abs(lit.z))) <= cfg.least_light) {
            continue;
        }

        let ray_result = raymarch_primary(
            march_from,
            light.center,
            32,
            sdf_in,
            sdf_in_sampler,
            camera_params,
            0.3
        );

        if (ray_result.success > 0) {
            probe_irradiance += lit;
        }
    }

    store_probe(tile_xy, frame_index, halton_jitter, probe_irradiance);
}