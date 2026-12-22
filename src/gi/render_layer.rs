use bevy::camera::visibility::Layer;

pub const LAYER_FLOOR_ID: Layer = 1;
pub const LAYER_WALLS_ID: Layer = 2;
pub const LAYER_OBJECTS_ID: Layer = 3;

pub const CAMERA_LAYER_FLOOR: &[Layer] = &[LAYER_FLOOR_ID];
pub const CAMERA_LAYER_WALLS: &[Layer] = &[LAYER_WALLS_ID];
pub const CAMERA_LAYER_OBJECTS: &[Layer] = &[LAYER_OBJECTS_ID];

/// What lies far behind the play: drawn under the floor, the walls and the
/// objects, and behind the light fog, which lies whole in front of it.
pub const LAYER_FAR_ID: Layer = 4;
pub const CAMERA_LAYER_FAR: &[Layer] = &[LAYER_FAR_ID];

pub const ALL_LAYERS: &[Layer] = &[LAYER_FLOOR_ID, LAYER_WALLS_ID, LAYER_OBJECTS_ID];

pub const LAYER_POST_PROCESSING_ID: Layer = 42;
pub const CAMERA_LAYER_POST_PROCESSING: &[Layer] = &[LAYER_POST_PROCESSING_ID];
