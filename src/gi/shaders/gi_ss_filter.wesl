import super::gi_types::{LightPassParams, ProbeDataBuffer};
import super::gi_camera::{CameraParams, screen_to_world, screen_to_ndc, world_to_sdf_uv, bilinear_sample_r, face_of, sdf_lit_kind};
import super::gi_raymarch::{raymarch_primary_from, lit_from, first_primary_step};

@group(0) @binding(0) var<uniform> camera_params:     CameraParams;
@group(0) @binding(1) var<uniform> cfg:               LightPassParams;
@group(0) @binding(2) var<storage> probes:            ProbeDataBuffer;
@group(0) @binding(3) var          sdf_in:            texture_2d<f32>;
@group(0) @binding(4) var          sdf_in_sampler:    sampler;
@group(0) @binding(5) var          ss_blend_in:       texture_storage_2d<rgba32float, read>;
@group(0) @binding(6) var          ss_filter_out:     texture_storage_2d<rgba16float, write>;

// Spatial Gaussian: standard bilateral, sigma = probe_size pixels.
// Adjacent probes are probe_size pixels apart → weight ≈ 0.61.
fn gauss_spatial(d_pixels: f32, probe_size: f32) -> f32 {
    let sigma = probe_size;
    return exp(-d_pixels * d_pixels / (2.0 * sigma * sigma));
}

// Range Gaussian: standard bilateral, sigma = 6.5 irradiance units (1.0 shows
// a sprite as drawn). Preserves shadow edges while smoothing within
// uniform-lit regions.
fn gauss_range(irradiance_diff: f32) -> f32 {
    let sigma = 6.5;
    return exp(-irradiance_diff * irradiance_diff / (2.0 * sigma * sigma));
}


// The blended probe field at a screen position, interpolated between the
// four probes whose cell centres surround it.
fn blend_bilinear(screen_pose: vec2<i32>) -> vec3<f32> {
    let p = (vec2<f32>(screen_pose) + 0.5) / f32(cfg.probe_size) - 0.5;
    let p0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(p0);
    let dims = vec2<i32>(textureDimensions(ss_blend_in)) - vec2<i32>(1);
    let a = clamp(p0, vec2<i32>(0), dims);
    let b = clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0), dims);
    let c = clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0), dims);
    let d = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), dims);
    let top = mix(textureLoad(ss_blend_in, a).xyz, textureLoad(ss_blend_in, b).xyz, f.x);
    let bot = mix(textureLoad(ss_blend_in, c).xyz, textureLoad(ss_blend_in, d).xyz, f.x);
    return mix(top, bot, f.y);
}

fn sdf_at(p: vec2<f32>) -> f32 {
    return bilinear_sample_r(sdf_in, sdf_in_sampler,
        world_to_sdf_uv(p, camera_params.view_proj, camera_params.inv_sdf_scale));
}

// A probe a tap reads: its world position (xy), how far outside an occluder
// it is (z), and whether it is on screen (w, 1 or 0); and its blended light.
struct Tap {
    place: vec4<f32>,
    light: vec3<f32>,
    // How the occluder a probe is inside is lit (`sdf_lit_kind`).
    kind:  vec3<f32>,
}

fn read_tap(p_grid_pose: vec2<i32>, eps: f32) -> Tap {
    // Use probe tile center so distance is symmetric within the tile.
    let p_screen_pose = p_grid_pose * cfg.probe_size + cfg.probe_size / 2;

    // Discard offscreen;
    let p_ndc = screen_to_ndc(p_screen_pose, camera_params.screen_size, camera_params.screen_size_inv);
    if any(p_ndc < vec2<f32>(-1.0)) || any(p_ndc > vec2<f32>(1.0)) {
        return Tap(vec4<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    }

    let p_world_pose = screen_to_world(
        p_screen_pose,
        camera_params.screen_size,
        camera_params.inverse_view_proj,
        camera_params.screen_size_inv,
    );

    let p_sample = textureLoad(ss_blend_in, p_grid_pose).xyz;

    let probe_sdf = sdf_at(p_world_pose);
    let probe_outside  = smoothstep(-eps, eps, probe_sdf);
    // Read only for a probe inside an occluder: no other is asked its kind.
    var kind = vec3<f32>(0.0);
    if probe_sdf < 0.0 {
        kind = sdf_lit_kind(sdf_in, sdf_in_sampler,
            world_to_sdf_uv(p_world_pose, camera_params.view_proj, camera_params.inv_sdf_scale));
    }
    return Tap(vec4<f32>(p_world_pose, probe_outside, 1.0), p_sample, kind);
}

// Every pixel of a work group reads its taps from the same few probes, so
// the group reads each of them once, here, and its pixels read them from
// this. It holds up to 8x8 probes: at a probe size of 4, a kernel of up to
// 3 either way. Past that, each pixel reads its own taps.
var<workgroup> group_tap_place: array<vec4<f32>, 64>;
var<workgroup> group_tap_light: array<vec3<f32>, 64>;
var<workgroup> group_tap_kind: array<vec3<f32>, 64>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) invocation_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    let kernel_hl = i32(cfg.smooth_kernel_size_w);
    let kernel_hr = i32(cfg.smooth_kernel_size_h);
    let eps = camera_params.pixel_world_size.x * f32(cfg.probe_size) * cfg.boundary_cells;
    let group_cells = 8 / cfg.probe_size;
    let tile = vec2<i32>(group_cells + 2 * kernel_hl, group_cells + 2 * kernel_hr);
    let tiled = 8 % cfg.probe_size == 0 && tile.x * tile.y <= 64;
    let tile_origin = vec2<i32>(group_id.xy) * group_cells - vec2<i32>(kernel_hl, kernel_hr);
    if tiled {
        let i = i32(local_index);
        if i < tile.x * tile.y {
            let tap = read_tap(tile_origin + vec2<i32>(i % tile.x, i / tile.x), eps);
            group_tap_place[i] = tap.place;
            group_tap_light[i] = tap.light;
            group_tap_kind[i] = tap.kind;
        }
    }
    workgroupBarrier();

    let screen_pose        = vec2<i32>(invocation_id.xy);
    let sample_world_pose  = screen_to_world(
        screen_pose,
        camera_params.screen_size,
        camera_params.inverse_view_proj,
        camera_params.screen_size_inv,
    );

    let base_probe_grid_pose   = screen_pose / cfg.probe_size;

    // Reference irradiance for the range term: the blended probes around
    // this pixel, bilinearly interpolated at the pixel's position. One probe
    // per cell as the reference stepped the output at every cell edge
    // wherever neighboring probes differ, which is every occluder boundary.
    let base_probe_sample      = blend_bilinear(screen_pose);

    // Inside/outside classification at the pixel itself. The SDF is the one
    // smooth signal we have at pixel resolution; classifying at the cell
    // centre instead quantized a wall's lit face (the strip between a piece
    // and its shrunk occluder, a few pixels) to whole 4-pixel cells, so a
    // face lit up or not by where it fell on the cell grid. The smoothstep
    // keeps a moving occluder's edge from popping.
    let sample_sdf = sdf_at(sample_world_pose);
    let sample_outside = smoothstep(-eps, eps, sample_sdf);
    // The march fails at once from a point nearer the boundary than its
    // own minimum distance, which every pixel on the lit face is. Such a
    // pixel marches from itself pushed out along the SDF gradient to that
    // distance, so the face is classified at pixel resolution and still
    // sees only the probes it has line of sight to.
    let march_from = lit_from(sample_world_pose, sample_sdf, sdf_in, sdf_in_sampler, camera_params);
    // Every tap's march leaves from here: its first step is taken once.
    let first = first_primary_step(march_from, 0.0, camera_params);

    var total_w = 0.0;
    var total_q = vec3<f32>(0.0);
    // What every tap gives, kept for a pixel in the open that has no probe
    // in the open within reach: a slit between two occluders.
    var any_w = 0.0;
    var any_q = vec3<f32>(0.0);
    // How much the pixel takes from probes inside occluders: all of it
    // when it is inside one or on a drawing's face, the strip of a drawing
    // outside its occluder, which the occluder says the width of; none
    // past that. The step is one pixel inside the drawing's edge, within a
    // quarter pixel either way: the last pixel of a wall is lit as the room
    // beside it. A step on the edge itself leaves, wherever the edge falls
    // between two pixels, a pixel of the room that takes some of the
    // wall's light, and that is a bright line along the inside of a dark
    // room; a wall one pixel thinner is not seen.
    let sample_kind = sdf_lit_kind(sdf_in, sdf_in_sampler,
        world_to_sdf_uv(sample_world_pose, camera_params.view_proj, camera_params.inv_sdf_scale));
    let face = face_of(sample_kind.z);
    let pixel = camera_params.pixel_world_size.x;
    let from_inside = 1.0 - smoothstep(face - 1.25 * pixel, face - 0.75 * pixel, sample_sdf);
    var total_samples = 0;

    for (var i = -kernel_hl; i <= kernel_hl; i++) {
        for (var j = -kernel_hr; j <= kernel_hr; j++) {

            let offset = vec2<i32>(i, j);

            let p_grid_pose   = base_probe_grid_pose + offset;
            var tap: Tap;
            if tiled {
                let k = p_grid_pose - tile_origin;
                let t = k.y * tile.x + k.x;
                tap = Tap(group_tap_place[t], group_tap_light[t], group_tap_kind[t]);
            } else {
                tap = read_tap(p_grid_pose, eps);
            }
            if tap.place.w <= 0.0 {
                continue;
            }
            let p_world_pose  = tap.place.xy;
            let probe_outside = tap.place.z;
            let p_sample      = tap.light;

            // Penalise cross-boundary pairs: falls to 0 when sample and probe are
            // on opposite sides, stays near 1 when they are on the same side.
            // Across a thin occluder it never falls far, since the band is
            // wider than the occluder: the two rules below are for that.
            let cross_w = 1.0 - abs(sample_outside - probe_outside);
            if cross_w <= 0.0 { continue; }

            let d = distance(p_world_pose, sample_world_pose);
            let x = distance(p_sample, base_probe_sample);
            let pws = camera_params.pixel_world_size.x;
            let probe_size_f = f32(cfg.probe_size);
            var g = gauss_spatial(d / pws, probe_size_f) * gauss_range(x) * cross_w;
            any_q += p_sample * g;
            any_w += g;

            // A pixel in the open, past a drawing's face, takes nothing
            // from a probe inside an occluder: what lights the inside of a
            // wall (the sky a shade's grid gives it, a lamp on its far
            // face) is not what lights the room beside it. The other way
            // stays, so a wall is lit by the room at its face.
            let probe_open = probe_outside > 0.5;
            // Two points inside occluders share light only when their
            // occluders are lit the same way: what is inside a wall a lamp
            // lights through is not what is inside a platform that takes
            // none, and where the two touch, the wall's light is not drawn
            // onto the platform's end. It tells two occluders apart by
            // their numbers alone: two that touch and are lit alike share
            // their light, whatever they stand for. The distance texture
            // has no channel left for a mark of its own.
            if sample_sdf < 0.0 && !probe_open && any(abs(tap.kind - sample_kind) > vec3<f32>(1e-4)) {
                continue;
            }
            if !probe_open {
                g *= from_inside;
                if g <= 0.0 {
                    continue;
                }
            }
            // A pixel clear of every drawing and a probe in the open see
            // each other or do not, however near an edge they are: a thin
            // wall stands between a room and the sky on its far side. A
            // pixel on a drawing, its face included, is tested only
            // against a probe clearly in the open, so the face goes on
            // into the rest of the drawing with no step.
            let clear = from_inside <= 0.0;
            let both_clearly_open = sample_outside * probe_outside > 0.5;
            if probe_open && (clear || both_clearly_open) && raymarch_primary_from(march_from, first, p_world_pose,
                8,
                sdf_in,
                sdf_in_sampler,
                camera_params).success <= 0 {
                continue;
            }

            total_q += p_sample * g;
            total_w += g;
        }
    }

    var irradiance = vec3<f32>(0.0);
    if (total_w > 0.0) {
        irradiance = total_q / total_w;
    } else if (any_w > 0.0) {
        irradiance = any_q / any_w;
    }

    textureStore(ss_filter_out, screen_pose, vec4<f32>(irradiance.xyz, 1.0));
}
