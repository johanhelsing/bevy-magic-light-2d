struct LightSource {
    center:         vec2<f32>,
    intensity:      f32,
    color:          vec3<f32>,
    reach:          f32,
    power:          f32,
    tail:           f32,
    cone_dir:       vec2<f32>,
    cone_cos:       f32,
    cone_cos_inner: f32,
    cone_near_fade: f32,
}

struct LightSourceBuffer {
    count: u32,
    data:  array<LightSource>,
}

struct Quaternion {
    data: vec4<f32>,
}

struct LightOccluder {
    center: vec2<f32>,
    rotation: Quaternion,
    h_extent: vec2<f32>,
    radius: f32,
    kind: u32,
    params_a: vec4<f32>,
    params_b: vec4<f32>,
    lit_depth: f32,
    lit_floor: f32,
    lit_through: f32,
    // How far its drawing reaches outside it (`LightOccluder2D::face`).
    face: f32,
    // 0 a shape of its own, 1 a fill, 2 an outline stretch (`OccluderPart`).
    part: u32,
    // A fill's outline stretches, after every occluder the pass walks, and
    // how deep inside they are measured (`gi/outline_lists.rs`).
    list_start: u32,
    list_len: u32,
    list_reach: f32,
}

struct LightOccluderBuffer {
    count: u32,
    data:  array<LightOccluder>,
}

struct ProbeData {
    pose: vec2<f32>,
}

struct ProbeDataBuffer {
    count: u32,
    data:  array<ProbeData>,
}

struct LightPassParams {
    frame_counter:          i32,
    probe_size:             i32,
    probe_atlas_cols:       i32,
    probe_atlas_rows:       i32,
    skylight_color:         vec3<f32>,

    reservoir_size:         u32,
    smooth_kernel_size_h:   u32,
    smooth_kernel_size_w:   u32,
    direct_light_contrib:   f32,
    indirect_light_contrib: f32,

    indirect_rays_per_sample:    i32,
    indirect_rays_radius_factor: f32,
    boundary_cells:              f32,
    least_light:                 f32,
}

struct SkyShade {
    center:   vec2<f32>,
    rotation: Quaternion,
    h_extent: vec2<f32>,
    radius:   f32,
    kind:     u32,
    params_a: vec4<f32>,
    params_b: vec4<f32>,
    strength: f32,
    fade:     f32,
    grid_size: vec2<u32>,
    grid_at:   u32,
}

// How far the sky has come to each corner of every shade's grid, one
// shade's after another's (`SkyShadeGrid2D`).
struct SkyGridBuffer {
    count: u32,
    data:  array<f32>,
}

struct SkyShadeBuffer {
    count: u32,
    data:  array<SkyShade>,
}
