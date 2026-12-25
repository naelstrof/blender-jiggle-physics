import bpy, math, cProfile, pstats, gpu, os, shutil
from bpy.types import Scene, Panel, Operator, Menu, PoseBone, SpaceView3D, Object, PropertyGroup, Collection
from bpy.props import StringProperty, EnumProperty, BoolProperty, IntProperty, FloatProperty, FloatVectorProperty, PointerProperty
from bl_operators.presets import AddPresetBase
from bl_ui.utils import PresetPanel
from mathutils import Vector, Matrix, Euler, Quaternion, geometry
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from bpy_extras import anim_utils

# For debugging the NLA Bake operation
import time
from bpy.app.handlers import persistent

class BakeDebugger:
    def __init__(self):
        self.log_entries = []
        self.start_time = None
        self.frame_times = {}
        self.object_evaluations = {}
        self.modifier_evaluations = {}
        
    def start_logging(self):
        self.log_entries = []
        self.start_time = time.time()
        self.frame_times = {}
        self.object_evaluations = {}
        self.modifier_evaluations = {}
        self.log("=== STARTING NLA BAKE DEBUG SESSION ===")
        
    def log(self, message):
        timestamp = time.time() - self.start_time if self.start_time else 0
        entry = f"[{timestamp:.3f}s] {message}"
        self.log_entries.append(entry)
        print(entry)  # Also print to console
        
    def log_frame_start(self, frame):
        self.frame_start_time = time.time()
        self.log(f"--- FRAME {frame} START ---")
        
    def log_frame_end(self, frame):
        frame_duration = time.time() - self.frame_start_time
        self.frame_times[frame] = frame_duration
        self.log(f"--- FRAME {frame} END ({frame_duration:.3f}s) ---")
        
    def log_object_evaluation(self, obj_name, obj_type):
        if obj_name not in self.object_evaluations:
            self.object_evaluations[obj_name] = 0
        self.object_evaluations[obj_name] += 1
        self.log(f"EVALUATING OBJECT: {obj_name} ({obj_type})")
        
    def log_modifier_evaluation(self, obj_name, mod_name, mod_type):
        key = f"{obj_name}.{mod_name}"
        if key not in self.modifier_evaluations:
            self.modifier_evaluations[key] = 0
        self.modifier_evaluations[key] += 1
        self.log(f"EVALUATING MODIFIER: {obj_name}.{mod_name} ({mod_type})")
        
    def generate_report(self):
        total_time = time.time() - self.start_time if self.start_time else 0
        
        report = []
        report.append("=== NLA BAKE PERFORMANCE REPORT ===")
        report.append(f"Total bake time: {total_time:.3f}s")
        report.append("")
        
        # Frame timing analysis
        if self.frame_times:
            report.append("FRAME TIMING:")
            avg_frame_time = sum(self.frame_times.values()) / len(self.frame_times)
            slowest_frame = max(self.frame_times.items(), key=lambda x: x[1])
            fastest_frame = min(self.frame_times.items(), key=lambda x: x[1])
            
            report.append(f"  Average frame time: {avg_frame_time:.3f}s")
            report.append(f"  Slowest frame: {slowest_frame[0]} ({slowest_frame[1]:.3f}s)")
            report.append(f"  Fastest frame: {fastest_frame[0]} ({fastest_frame[1]:.3f}s)")
            report.append("")
        
        # Object evaluation analysis
        if self.object_evaluations:
            report.append("MOST EVALUATED OBJECTS:")
            sorted_objects = sorted(self.object_evaluations.items(), key=lambda x: x[1], reverse=True)
            for obj_name, count in sorted_objects[:20]:  # Top 20
                report.append(f"  {obj_name}: {count} evaluations")
            report.append("")
        
        # Modifier evaluation analysis
        if self.modifier_evaluations:
            report.append("MOST EVALUATED MODIFIERS:")
            sorted_modifiers = sorted(self.modifier_evaluations.items(), key=lambda x: x[1], reverse=True)
            for mod_key, count in sorted_modifiers[:20]:  # Top 20
                report.append(f"  {mod_key}: {count} evaluations")
            report.append("")
        
        # Full log
        report.append("FULL LOG:")
        report.extend(self.log_entries)
        
        return "\n".join(report)
    
    def save_to_text_block(self, name="NLA_Bake_Debug_Log"):
        report = self.generate_report()
        
        # Create or update text block in Blender
        if name in bpy.data.texts:
            text_block = bpy.data.texts[name]
            text_block.clear()
        else:
            text_block = bpy.data.texts.new(name)
        
        text_block.write(report)
        return text_block

# Global debugger instance
_bake_debugger = BakeDebugger()

# Monkey patch some Blender functions to intercept evaluations
original_object_update = None
original_modifier_update = None

def debug_object_update(self, context, depsgraph):
    """Intercept object updates during baking"""
    if _jiggle_globals.jiggle_baking:
        _bake_debugger.log_object_evaluation(self.name, self.type)
    
    if original_object_update:
        return original_object_update(self, context, depsgraph)

@persistent
def debug_frame_change_pre(scene, depsgraph):
    """Log when frame changes during baking"""
    if _jiggle_globals.jiggle_baking and scene.jiggle.bake_debug: # Check if Debug flag is ON
        _bake_debugger.log_frame_start(scene.frame_current)

@persistent  
def debug_frame_change_post(scene, depsgraph):
    """Log when frame processing completes during baking"""
    if _jiggle_globals.jiggle_baking and scene.jiggle.bake_debug: # Check if Debug flag is ON
        _bake_debugger.log_frame_end(scene.frame_current)
        
        # Log which objects were evaluated this frame
        for obj in scene.objects:
            # Check if object was recently evaluated by looking at its dependency graph
            if hasattr(depsgraph, 'object_instances'):
                for instance in depsgraph.object_instances:
                    if instance.object == obj:
                        _bake_debugger.log_object_evaluation(obj.name, obj.type)
                        
                        # Log modifiers on this object
                        for modifier in obj.modifiers:
                            if modifier.show_viewport:
                                _bake_debugger.log_modifier_evaluation(obj.name, modifier.name, modifier.type)

ZERO_VEC = Vector((0,0,0))
IDENTITY_MAT = Matrix.Identity(4)
IDENTITY_QUAT = Quaternion()
# We merge bones that are closer than this as bones perfectly on top of each other don't work well with jiggle physics.
MERGE_BONE_THRESHOLD = 0.01

# Simple 3D/4D noise function for wind turbulence
def noise_hash(x, y, z, w=0):
    """Simple hash function for noise generation"""
    import math
    n = math.sin(x * 12.9898 + y * 78.233 + z * 37.719 + w * 17.389) * 43758.5453
    return n - math.floor(n)

def smooth_step(t):
    """Smoothstep interpolation function"""
    return t * t * (3.0 - 2.0 * t)

def noise_3d(x, y, z):
    """Simple 3D noise function (Perlin-like)"""
    import math

    # Get integer and fractional parts
    xi = math.floor(x)
    yi = math.floor(y)
    zi = math.floor(z)

    xf = x - xi
    yf = y - yi
    zf = z - zi

    # Smooth the fractional parts
    u = smooth_step(xf)
    v = smooth_step(yf)
    w = smooth_step(zf)

    # Hash coordinates of the 8 cube corners
    n000 = noise_hash(xi, yi, zi)
    n100 = noise_hash(xi + 1, yi, zi)
    n010 = noise_hash(xi, yi + 1, zi)
    n110 = noise_hash(xi + 1, yi + 1, zi)
    n001 = noise_hash(xi, yi, zi + 1)
    n101 = noise_hash(xi + 1, yi, zi + 1)
    n011 = noise_hash(xi, yi + 1, zi + 1)
    n111 = noise_hash(xi + 1, yi + 1, zi + 1)

    # Trilinear interpolation
    x00 = n000 * (1 - u) + n100 * u
    x10 = n010 * (1 - u) + n110 * u
    x01 = n001 * (1 - u) + n101 * u
    x11 = n011 * (1 - u) + n111 * u

    y0 = x00 * (1 - v) + x10 * v
    y1 = x01 * (1 - v) + x11 * v

    return y0 * (1 - w) + y1 * w

def noise_4d(x, y, z, w):
    """Simple 4D noise function (Perlin-like)"""
    import math

    # Get integer and fractional parts
    xi = math.floor(x)
    yi = math.floor(y)
    zi = math.floor(z)
    wi = math.floor(w)

    xf = x - xi
    yf = y - yi
    zf = z - zi
    wf = w - wi

    # Smooth the fractional parts
    u = smooth_step(xf)
    v = smooth_step(yf)
    s = smooth_step(zf)
    t = smooth_step(wf)

    # Hash coordinates of the 16 hypercube corners
    n0000 = noise_hash(xi, yi, zi, wi)
    n1000 = noise_hash(xi + 1, yi, zi, wi)
    n0100 = noise_hash(xi, yi + 1, zi, wi)
    n1100 = noise_hash(xi + 1, yi + 1, zi, wi)
    n0010 = noise_hash(xi, yi, zi + 1, wi)
    n1010 = noise_hash(xi + 1, yi, zi + 1, wi)
    n0110 = noise_hash(xi, yi + 1, zi + 1, wi)
    n1110 = noise_hash(xi + 1, yi + 1, zi + 1, wi)

    n0001 = noise_hash(xi, yi, zi, wi + 1)
    n1001 = noise_hash(xi + 1, yi, zi, wi + 1)
    n0101 = noise_hash(xi, yi + 1, zi, wi + 1)
    n1101 = noise_hash(xi + 1, yi + 1, zi, wi + 1)
    n0011 = noise_hash(xi, yi, zi + 1, wi + 1)
    n1011 = noise_hash(xi + 1, yi, zi + 1, wi + 1)
    n0111 = noise_hash(xi, yi + 1, zi + 1, wi + 1)
    n1111 = noise_hash(xi + 1, yi + 1, zi + 1, wi + 1)

    # 4D interpolation
    x000 = n0000 * (1 - u) + n1000 * u
    x100 = n0100 * (1 - u) + n1100 * u
    x010 = n0010 * (1 - u) + n1010 * u
    x110 = n0110 * (1 - u) + n1110 * u

    x001 = n0001 * (1 - u) + n1001 * u
    x101 = n0101 * (1 - u) + n1101 * u
    x011 = n0011 * (1 - u) + n1011 * u
    x111 = n0111 * (1 - u) + n1111 * u

    y00 = x000 * (1 - v) + x100 * v
    y10 = x010 * (1 - v) + x110 * v
    y01 = x001 * (1 - v) + x101 * v
    y11 = x011 * (1 - v) + x111 * v

    z0 = y00 * (1 - s) + y10 * s
    z1 = y01 * (1 - s) + y11 * s

    return z0 * (1 - t) + z1 * t

def get_wind_force(position, wind_direction, wind_speed, turbulence_scale, evolution):
    """Calculate wind force at a given world position using 3D/4D noise"""
    if turbulence_scale <= 0:
        return wind_direction * wind_speed

    # Sample position in noise field (scaled by turbulence)
    sample_pos = position / turbulence_scale

    # Offset sample position by wind direction and speed (creates flowing effect)
    offset = wind_direction * wind_speed * evolution
    sample_x = sample_pos.x + offset.x
    sample_y = sample_pos.y + offset.y
    sample_z = sample_pos.z + offset.z

    # Use 4D noise if evolution speed is non-zero, otherwise 3D
    if evolution > 0:
        noise_val = noise_4d(sample_x, sample_y, sample_z, evolution)
    else:
        noise_val = noise_3d(sample_x, sample_y, sample_z)

    # Convert noise from [0,1] to [-1,1] range for turbulence
    turbulence = (noise_val * 2.0 - 1.0)

    # Create turbulent wind direction
    # Add perpendicular components for swirling effect
    up = Vector((0, 0, 1))
    if abs(wind_direction.dot(up)) > 0.99:
        up = Vector((1, 0, 0))

    perp1 = wind_direction.cross(up).normalized()
    perp2 = wind_direction.cross(perp1).normalized()

    # Sample noise for each perpendicular direction
    turb_x = noise_3d(sample_x + 100, sample_y, sample_z) * 2.0 - 1.0
    turb_y = noise_3d(sample_x, sample_y + 100, sample_z) * 2.0 - 1.0

    # Combine base wind direction with turbulence
    wind_force = wind_direction * wind_speed * (1.0 + turbulence * 0.5)
    wind_force += perp1 * turb_x * wind_speed * 0.3
    wind_force += perp2 * turb_y * wind_speed * 0.3

    return wind_force

class AreaProperties:
    def __init__(self):
        self.overlay_pose = False
        self.overlay_simulation = False

class JiggleGlobals:
    def __init__(self):
        self.is_rendering = False
        self.is_preroll = False
        self.is_animation_playing = False
        self.profiler = cProfile.Profile()
        self.area_overlays = {}
        self.physics_resetting = False
        self.jiggle_object_virtual_point_cache = {}
        self.jiggle_scene_virtual_point_cache = []
        self.jiggle_scene_cache_scene = None
        self.jiggle_scene_cache_objects = ()
        self.jiggle_baking = False
        self.overlay_handler = None
        self.propagating_props = False
        self.bake_scene_name = None
        self.bake_view_layer_name = None

    def get_area_overlay_properties(self, area):
        area_pointer = area.as_pointer()
        if area_pointer not in self.area_overlays:
            self.area_overlays[area_pointer] = AreaProperties()
        return self.area_overlays[area_pointer]
    def update_overlay_draw_handler(self):
        if self.overlay_handler is not None:
            SpaceView3D.draw_handler_remove(self.overlay_handler, 'WINDOW')

        self.overlay_handler = None
        # FIXME: This doesn't handle areas being destroyed
        for area_pointer, area_props in self.area_overlays.items():
            if area_props.overlay_simulation or area_props.overlay_pose:
                self.overlay_handler = SpaceView3D.draw_handler_add(draw_callback, (), 'WINDOW', 'POST_VIEW')
                break
    def clear_per_object_caches(self):
        self.jiggle_object_virtual_point_cache.clear()
        self.clear_per_frame_caches()
    def clear_object_cache(self, obj):
        self.jiggle_object_virtual_point_cache.pop(obj, None)
        self.clear_per_frame_caches()
    def clear_per_frame_caches(self):
        self.jiggle_scene_virtual_point_cache.clear()
        self.jiggle_scene_cache_scene = None
        self.jiggle_scene_cache_objects = ()
    def on_unregister(self):
        self.is_rendering = False
        self.is_preroll = False
        self.profiler = None
        self.area_overlays.clear()
        self.physics_resetting = False
        self.clear_per_object_caches()
        self.propagating_props = False
        if self.overlay_handler is not None:
            SpaceView3D.draw_handler_remove(self.overlay_handler, 'WINDOW')
            self.overlay_handler = None


_jiggle_globals = JiggleGlobals()

def get_area_overlay_value(area, property_name):
    if area is None or area.type != 'VIEW_3D':
        return False
    return getattr(_jiggle_globals.get_area_overlay_properties(area), property_name)

def set_area_overlay_value(area, property_name, value):
    if area is None or area.type != 'VIEW_3D':
        return
    setattr(_jiggle_globals.get_area_overlay_properties(area), property_name, bool(value))
    _jiggle_globals.update_overlay_draw_handler()
    area.tag_redraw()

def get_show_rest_pose(self):
    return get_area_overlay_value(bpy.context.area, 'overlay_pose')

def set_show_rest_pose(self, value):
    set_area_overlay_value(bpy.context.area, 'overlay_pose', value)

def get_show_simulation(self):
    return get_area_overlay_value(bpy.context.area, 'overlay_simulation')

def set_show_simulation(self, value):
    set_area_overlay_value(bpy.context.area, 'overlay_simulation', value)

class JiggleSettings:
    def __init__(self, root_elasticity, angle_elasticity, length_elasticity, elasticity_soften, gravity, blend, air_drag, friction, collision_radius):
        self.angle_elasticity = angle_elasticity
        self.length_elasticity = length_elasticity
        self.root_elasticity = root_elasticity
        self.elasticity_soften = elasticity_soften
        self.gravity = gravity
        self.blend = blend
        self.air_drag = air_drag
        self.friction = friction
        self.collision_radius = collision_radius
    @classmethod
    def from_bone(cls, bone):
        return cls(bone.jiggle_root_elasticity, bone.jiggle_angle_elasticity, bone.jiggle_length_elasticity, bone.jiggle_elasticity_soften, bone.jiggle_gravity, bone.jiggle_blend, bone.jiggle_air_drag, bone.jiggle_friction, bone.jiggle_collision_radius)

STATIC_JIGGLE_SETTINGS = JiggleSettings(1.0,1.0,1.0,0.0,0.0,1.0,0.0,1.0,0.1)

def get_jiggle_settings(bone, static=False):
    if static:
        while not bone.jiggle.enable:
            if not bone.parent:
                return STATIC_JIGGLE_SETTINGS
            bone = bone.parent
        return JiggleSettings(1.0,1.0,1.0,0.0,0.0,bone.jiggle_blend,0.0,1.0,0.1)
    return JiggleSettings.from_bone(bone)

class VirtualParticle:
    def read(self):
        self.obj_world_matrix = self.obj.matrix_world
        self.bone = self.obj.pose.bones[self.bone_name]

        match self.particleType:
            case 'normal':
                self.position = self.bone.jiggle.position1.copy()
                self.position_last = self.bone.jiggle.position_last1
                self.rest_pose_position = self.bone.jiggle.rest_pose_position1
                self.pose = (self.obj_world_matrix@self.bone.head)
                self.working_position = self.position.copy()
                self.jiggle_settings = get_jiggle_settings(self.bone, self.static)
            case 'backProject':
                self.position = self.bone.jiggle.position0.copy()
                self.position_last = self.bone.jiggle.position_last0
                self.rest_pose_position = self.bone.jiggle.rest_pose_position0
                self.jiggle_settings = STATIC_JIGGLE_SETTINGS
                headpos = self.bone.head
                tailpos = self.bone.tail
                diff = (headpos-tailpos)
                if diff.length < MERGE_BONE_THRESHOLD:
                    diff = diff.normalized()*MERGE_BONE_THRESHOLD*2
                self.pose = self.obj_world_matrix@(diff+headpos)
                self.parent_pose = self.obj_world_matrix@((diff*2.0)+headpos)
                self.working_position = self.pose.copy()
            case 'forwardProject':
                self.position = self.bone.jiggle.position2.copy()
                self.position_last = self.bone.jiggle.position_last2
                self.rest_pose_position = self.bone.jiggle.rest_pose_position2
                headpos = self.bone.head
                tailpos = self.bone.tail
                diff = tailpos - headpos
                if diff.length < MERGE_BONE_THRESHOLD:
                    diff = diff.normalized()*MERGE_BONE_THRESHOLD*2
                self.pose = self.obj_world_matrix@(headpos+diff)
                self.working_position = self.position.copy()
                self.jiggle_settings = get_jiggle_settings(self.bone, self.static)
        if self.parent:
            self.parent_pose = self.parent.pose
        self.desired_length_to_parent = max((self.pose - self.parent_pose).length, MERGE_BONE_THRESHOLD)
        self.needs_collision = self.get_needs_collision()

    def __init__(self, obj, bone, particleType, static=False):
        self.obj = obj
        self.obj_world_matrix = obj.matrix_world
        self.bone = bone
        self.bone_name = bone.name
        self.particleType = particleType
        self.static = static
        self.parent = None
        self.pose = ZERO_VEC
        self.parent_pose = ZERO_VEC
        self.rolling_error = IDENTITY_QUAT
        self.desired_length_to_parent = 1
        self.children = []
        self.jiggle_settings = None
        self.desired_constrain = ZERO_VEC
        self.needs_collision = False
        self.read()

    def set_parent(self, parent):
        self.parent = parent
        parent.set_child(self)
        self.parent_pose = parent.pose
        self.desired_length_to_parent = max((self.pose - self.parent_pose).length, MERGE_BONE_THRESHOLD)

    def set_child(self, child):
        child not in self.children and self.children.append(child)

    def write(self):
        match self.particleType:
            case 'backProject':
                self.bone.jiggle.position0 = self.position
                self.bone.jiggle.position_last0 = self.position_last
                self.bone.jiggle.rest_pose_position0 = self.rest_pose_position
            case 'normal':
                self.bone.jiggle.position1 = self.position
                self.bone.jiggle.position_last1 = self.position_last
                self.bone.jiggle.rest_pose_position1 = self.rest_pose_position
            case 'forwardProject':
                self.bone.jiggle.position2 = self.position
                self.bone.jiggle.position_last2 = self.position_last
                self.bone.jiggle.rest_pose_position2 = self.rest_pose_position

    def verlet_integrate(self, dt2, gravity, wind_force=ZERO_VEC):
        if not self.parent:
            return

        if self.parent.parent:
            settings = self.parent.jiggle_settings
        else:
            settings = self.jiggle_settings

        delta = self.position - self.position_last
        parent_delta = self.parent.position - self.parent.position_last
        local_space_velocity = (delta - parent_delta) * (1.0-settings.friction)
        velocity = (parent_delta + local_space_velocity) * (1.0-settings.air_drag)

        self.working_position = self.position + velocity + gravity * settings.gravity * dt2 + wind_force * dt2

    def mesh_collide(self, obj, depsgraph, pos):
        obj_mat = obj.matrix_world
        local_pos = obj_mat.inverted() @ pos
        world_rad = self.parent.jiggle_settings.collision_radius
        local_rad = world_rad / obj_mat.to_scale().x
        result, contact_pos, contact_norm, _ = obj.closest_point_on_mesh(
            local_pos,
            distance=local_rad,
            depsgraph=depsgraph)

        if not result:
            # colliding if diff vector from last position intersects with mesh
            last_pos = obj_mat.inverted() @ self.position_last
            diff = local_pos - last_pos
            result, contact_pos, contact_norm, _ = obj.ray_cast(
                last_pos,
                diff,
                distance=diff.length + local_rad,
                depsgraph=depsgraph)
            local_pos = last_pos
        
        # also not colliding if contacting a back face
        if not result or contact_norm.dot(contact_pos - local_pos) > 0:
            return pos
        contact_pos = obj_mat @ contact_pos
        norm = obj_mat.to_quaternion() @ contact_norm

        return contact_pos + norm * local_rad

    def empty_collide(self, collider, position):
        collider_matrix = collider.matrix_world

        local_radius = self.parent.jiggle_settings.collision_radius
        bone_matrix_world = (self.bone.id_data.matrix_world @ self.bone.matrix)
        world_radius = sum(bone_matrix_world.to_scale()) / 3.0 * local_radius

        world_vec = (position-collider_matrix.translation).normalized()*world_radius;
        local_vec = collider_matrix.inverted().to_3x3() @ world_vec

        local_working_position = collider_matrix.inverted() @ position
        local_radius = local_vec.length

        diff = local_working_position
        empty_radius = 1.0
        if diff.length-local_radius > empty_radius:
            return position
        local_working_position = diff.normalized() * (empty_radius+local_radius)
        return collider_matrix @ local_working_position

    def get_needs_collision(self):
        if not self.bone.jiggle.collider_type:
            return False
        if self.bone.jiggle.collider_type == 'Object':
            if not self.bone.jiggle.collider:
                return False
        else:
            if not self.bone.jiggle.collider_collection:
                return False
        return True

    def solve_collisions(self, depsgraph, position):
        if self.bone.jiggle.collider_type == 'Object':
            collider = self.bone.jiggle.collider
            if collider.type == 'MESH':
                return self.mesh_collide(collider, depsgraph, position)
            if collider.type == 'EMPTY':
                return self.empty_collide(collider, position)
        else:
            collider_collection = self.bone.jiggle.collider_collection
            for collider in collider_collection.objects:
                if collider.type == 'MESH':
                    position = self.mesh_collide(collider, depsgraph, position)
                if collider.type == 'EMPTY':
                    position = self.empty_collide(collider, position)
        return position

    def constrain_angle(self):
        parent_aim_pose = (self.parent_pose - self.parent.parent_pose).normalized()
        if not self.parent.parent:
            parent_aim = (self.parent.desired_constrain - self.parent.parent_pose).normalized()
        else:
            parent_aim = (self.parent.desired_constrain - self.parent.parent.desired_constrain).normalized()

        current_length = (self.working_position - self.parent.desired_constrain).length
        from_to_rot = parent_aim_pose.rotation_difference(parent_aim)
        current_pose_dir = (self.pose - self.parent_pose).normalized()
        constraintTarget = from_to_rot @ (current_pose_dir * current_length)

        error = (self.working_position - (self.parent.desired_constrain + constraintTarget)).length
        error /= self.desired_length_to_parent
        error = min(error, 1.0)
        error = pow(error, self.parent.jiggle_settings.elasticity_soften*self.parent.jiggle_settings.elasticity_soften)
        self.desired_constrain = self.working_position.lerp(self.parent.desired_constrain + constraintTarget, self.parent.jiggle_settings.angle_elasticity * self.parent.jiggle_settings.angle_elasticity * error)
        return self.parent.desired_constrain + constraintTarget

    def constrain(self, depsgraph):
        if not self.parent:
            return

        if not self.parent.parent:
            self.desired_constrain = self.working_position = self.working_position.lerp(self.pose, self.jiggle_settings.root_elasticity*self.jiggle_settings.root_elasticity)

            headpos = self.bone.head
            tailpos = self.bone.tail
            diff = (headpos-tailpos)
            self.parent.desired_constrain = self.desired_constrain + (self.obj_world_matrix.to_3x3()@diff)
            return

        # constrain angle
        forward_constraint = self.constrain_angle()

        if self.needs_collision:
            self.desired_constrain = self.solve_collisions(depsgraph, self.desired_constrain)

        length_elasticity = self.parent.jiggle_settings.length_elasticity * self.parent.jiggle_settings.length_elasticity
        if self.bone.bone.use_connect:
            length_elasticity = 1

        # constrain length
        diff = self.desired_constrain - self.parent.desired_constrain
        dir = diff.normalized()
        forward_constraint = self.desired_constrain.lerp(self.parent.desired_constrain + dir * self.desired_length_to_parent, length_elasticity)
        self.desired_constrain = forward_constraint

        if not self.needs_collision or self.parent.jiggle_settings.angle_elasticity == 1 and self.parent.jiggle_settings.length_elasticity == 1:
            self.working_position = forward_constraint
            return

        if len(self.children) > 0:
            child = self.children[0]

            aim_pose = (child.pose - self.parent_pose).normalized()
            aim = (child.working_position - self.parent.working_position).normalized()
            from_to_rot = aim_pose.rotation_difference(aim)
            parent_to_self = (self.pose - self.parent_pose).normalized()
            real_length = (self.working_position - self.parent.working_position).length
            targetPos = (from_to_rot@(parent_to_self*real_length)) + self.parent.working_position

            error = (self.working_position - targetPos).length
            error /= self.desired_length_to_parent
            error = min(error, 1.0)
            error = pow(error, self.parent.jiggle_settings.elasticity_soften*self.parent.jiggle_settings.elasticity_soften)
            backward_constraint = self.working_position.lerp(targetPos, (self.parent.jiggle_settings.angle_elasticity * self.parent.jiggle_settings.angle_elasticity * error))

            child_length_elasticity = self.jiggle_settings.length_elasticity * self.jiggle_settings.length_elasticity
            if child.bone.bone.use_connect:
                child_length_elasticity = 1

            cdiff = backward_constraint - child.working_position
            cdir = cdiff.normalized()
            backward_constraint = backward_constraint.lerp(child.working_position + cdir * child.desired_length_to_parent, child_length_elasticity*0.5)
            self.working_position = forward_constraint.lerp(backward_constraint, 0.5)
        else:
            self.working_position = forward_constraint

    def finish_step(self):
        self.position_last = self.position
        self.position = self.working_position

    def apply_pose(self):
        if len(self.children) == 0:
            self.rest_pose_position = self.pose
            return
        child = self.children[0]

        inverted_obj_matrix = self.obj_world_matrix.inverted()

        local_pose = (inverted_obj_matrix@self.pose)
        local_child_pose = (inverted_obj_matrix@child.pose)
        local_child_working_position = (inverted_obj_matrix@child.working_position)
        local_working_position = (inverted_obj_matrix@self.working_position)

        self.rest_pose_position = self.pose

        if not self.parent:
            self.rolling_error = IDENTITY_QUAT
            return

        if len(self.children) == 1:
            cachedAnimatedVector = (local_child_pose - local_pose).normalized()
            simulatedVector = (local_child_working_position - local_working_position).normalized()
        else:
            cachedAnimatedVectorSum = ZERO_VEC.copy() 
            simulatedVectorSum = ZERO_VEC.copy()
            for child in self.children:
                local_child_pose = (inverted_obj_matrix@child.pose)
                local_child_working_position = (inverted_obj_matrix@child.working_position)
                cachedAnimatedVectorSum += (local_child_pose - local_pose).normalized()
                simulatedVectorSum += (local_child_working_position - local_working_position).normalized()
            cachedAnimatedVector = (cachedAnimatedVectorSum * (1.0/len(self.children))).normalized()
            simulatedVector = (simulatedVectorSum * (1.0/len(self.children))).normalized()
        animPoseToPhysicsPose = cachedAnimatedVector.rotation_difference(simulatedVector).slerp(IDENTITY_QUAT, 1-self.jiggle_settings.blend).normalized()

        loc, rot, scale = self.bone.matrix.decompose()
        if self.bone.bone.use_inherit_rotation:
            prot = self.parent.rolling_error.inverted().slerp(IDENTITY_QUAT, 1-self.jiggle_settings.blend)
        else:
            prot = IDENTITY_QUAT


        parent_pose_aim = local_pose - (inverted_obj_matrix@self.parent_pose) 
        adjusted_pose = (inverted_obj_matrix@self.parent.working_position) + (self.parent.rolling_error@parent_pose_aim)
        diff = (inverted_obj_matrix@self.working_position)-adjusted_pose

        loc = loc + (prot@diff) * self.jiggle_settings.blend
        self.bone.matrix = Matrix.Translation(loc) @ prot.to_matrix().to_4x4() @ animPoseToPhysicsPose.to_matrix().to_4x4() @ rot.to_matrix().to_4x4() @ Matrix.Diagonal(scale).to_4x4()
        self.rolling_error = self.parent.rolling_error.slerp(IDENTITY_QUAT, self.jiggle_settings.blend)@animPoseToPhysicsPose

def get_virtual_particles_obj(obj):
    global _jiggle_globals
    jiggle_object_virtual_point_cache = _jiggle_globals.jiggle_object_virtual_point_cache

    if obj in jiggle_object_virtual_point_cache:
        virtual_particles = jiggle_object_virtual_point_cache[obj]
        for particle in virtual_particles:
            particle.read()
        return jiggle_object_virtual_point_cache[obj]

    mark_jiggle_tree(obj)
    virtual_particles_cache = []
    bones = obj.pose.bones
    def visit(bone, last_particle=None):
        bone_jiggle = bone.jiggle
        static = not bone_jiggle.enable
        match bone.jiggle.mode:
            case 'normal':
                particle = VirtualParticle(obj, bone, 'normal', static)
                particle.set_parent(last_particle)
                virtual_particles_cache.append(particle)
                last_particle = particle
            case 'root':
                back_particle = VirtualParticle(obj, bone, 'backProject', static)
                virtual_particles_cache.append(back_particle)
                particle = VirtualParticle(obj, bone, 'normal', static)
                particle.set_parent(back_particle)
                virtual_particles_cache.append(particle)
                last_particle = particle
            case 'tip':
                particle = VirtualParticle(obj, bone, 'normal', static)
                particle.set_parent(last_particle)
                virtual_particles_cache.append(particle)
                tip = VirtualParticle(obj, bone, 'forwardProject', static)
                tip.set_parent(particle)
                virtual_particles_cache.append(tip)
                return
            case 'solo':
                back_particle = VirtualParticle(obj, bone, 'backProject', static)
                virtual_particles_cache.append(back_particle)
                particle = VirtualParticle(obj, bone, 'normal', static)
                particle.set_parent(back_particle)
                virtual_particles_cache.append(particle)
                tip = VirtualParticle(obj, bone, 'forwardProject', static)
                tip.set_parent(particle)
                virtual_particles_cache.append(tip)
                return
        for child in bone.children:
            if child.jiggle.mode == 'none':
                continue
            visit(child, last_particle)
    for bone in bones:
        if bone.jiggle.mode == 'root' or bone.jiggle.mode == 'solo':
            visit(bone)
    jiggle_object_virtual_point_cache[obj] = virtual_particles_cache
    return virtual_particles_cache

def get_virtual_particles(scene):
    global _jiggle_globals
    jiggle_baking = _jiggle_globals.jiggle_baking
    jiggle_scene_virtual_point_cache = _jiggle_globals.jiggle_scene_virtual_point_cache
    jiggle_objs = [obj for obj in scene.objects if obj.type == 'ARMATURE' and obj.jiggle.enable and not obj.jiggle.mute and (not obj.jiggle.freeze or jiggle_baking)]
    jiggle_scene_cache_objects = tuple(jiggle_objs)
    if _jiggle_globals.jiggle_scene_cache_scene == scene and _jiggle_globals.jiggle_scene_cache_objects == jiggle_scene_cache_objects:
        return jiggle_scene_virtual_point_cache

    scene_virtual_particles = []
    for obj in jiggle_objs:
        scene_virtual_particles.extend(get_virtual_particles_obj(obj))
    jiggle_scene_virtual_point_cache[:] = scene_virtual_particles
    _jiggle_globals.jiggle_scene_cache_scene = scene
    _jiggle_globals.jiggle_scene_cache_objects = jiggle_scene_cache_objects
    return jiggle_scene_virtual_point_cache

def lerp(a, b, t):
    return a + (b - a) * t

def is_bone_animated(armature, bone_name):
    anim_data = armature.animation_data
    if not anim_data or not anim_data.action:
        return False

    bone = armature.pose.bones.get(bone_name)
    if not bone:
        return False

    rotation_path = 'rotation_euler'
    rotation_count = 3
    if bone.rotation_mode == 'QUATERNION':
        rotation_path = 'rotation_quaternion'
        rotation_count = 4
    elif bone.rotation_mode == 'AXIS_ANGLE':
        rotation_path = 'rotation_axis_angle'
        rotation_count = 4

    transform_paths = {
        'Location': (bone.path_from_id('location'), 3),
        'Rotation': (bone.path_from_id(rotation_path), rotation_count),
        'Scale': (bone.path_from_id('scale'), 3),
    }

    if bpy.app.version < (5, 0, 0):
        fcurves = anim_data.action.fcurves
    else:
        slot = anim_data.action_slot
        if not slot:
            return False
        channelbag = anim_utils.action_get_channelbag_for_slot(anim_data.action, slot)
        if not channelbag:
            return False
        fcurves = channelbag.fcurves

    keyed_indices = {path: set() for path, _ in transform_paths.values()}
    for fcurve in fcurves:
        if fcurve.data_path in keyed_indices and len(fcurve.keyframe_points) > 0:
            keyed_indices[fcurve.data_path].add(fcurve.array_index)

    return all(
        set(range(component_count)).issubset(keyed_indices[path])
        for path, component_count in transform_paths.values()
    )

def reset_bone(b):
    head_pos = (b.id_data.matrix_world@b.head)
    tail_pos = (b.id_data.matrix_world@b.tail)

    b.jiggle.rest_pose_position0 = b.jiggle.position0 = b.jiggle.position_last0 = head_pos + (head_pos-tail_pos)
    b.jiggle.rest_pose_position1 = b.jiggle.position1 = b.jiggle.position_last1 = head_pos
    b.jiggle.rest_pose_position2 = b.jiggle.position2 = b.jiggle.position_last2 = tail_pos

def get_pose_bone_from_jiggle_settings(jiggle_settings):
    try:
        settings_pointer = jiggle_settings.as_pointer()
        return next(
            bone for bone in jiggle_settings.id_data.pose.bones
            if bone.jiggle.as_pointer() == settings_pointer
        )
    except (AttributeError, StopIteration, TypeError, RuntimeError):
        return None

def should_propagate_jiggle_props(context):
    scene_jiggle = getattr(getattr(context, 'scene', None), 'jiggle', None)
    return getattr(scene_jiggle, 'propagate_bone_settings', True)

def update_pose_bone_jiggle_prop(self,context,prop): 
    global _jiggle_globals
    if _jiggle_globals.propagating_props:
        return
    if context.mode != 'POSE':
        return
    if context.selected_pose_bones is None:
        return
    def keyframe(auto_key, b, prop):
        if auto_key and prop in ['jiggle_root_elasticity', 'jiggle_angle_elasticity', 'jiggle_length_elasticity', 'jiggle_elasticity_soften', 'jiggle_gravity', 'jiggle_blend', 'jiggle_air_drag', 'jiggle_friction']:
            b.keyframe_insert(data_path=prop, index=-1)
    auto_key = bpy.context.scene.tool_settings.use_keyframe_insert_auto
    if not should_propagate_jiggle_props(context):
        if self in context.selected_pose_bones:
            keyframe(auto_key, self, prop)
        return
    _jiggle_globals.propagating_props = True
    try:
        for b in context.selected_pose_bones:
            if b == self:
                keyframe(auto_key, b, prop)
                continue
            if getattr(b,prop) == getattr(self,prop):
                keyframe(auto_key, b, prop)
                continue
            setattr(b, prop, getattr(self,prop))
            keyframe(auto_key, b, prop)
    finally:
        _jiggle_globals.propagating_props = False

def mark_jiggle_tree(obj):
    if not obj or obj.type != 'ARMATURE':
        return
    global _jiggle_globals
    _jiggle_globals.clear_object_cache(obj)
    def visit(bone, last_jiggle_parent=None, promotion_queue=[]):
        jiggle_enabled = getattr(bone.jiggle, 'enable', False)
        jiggle_count = 0
        is_jiggle_root = last_jiggle_parent is None and jiggle_enabled
        if is_jiggle_root:
            last_jiggle_parent = bone
            bone.jiggle.mode = 'root'
        elif jiggle_enabled:
            last_bone = bone
            for promoted_bone in promotion_queue:
                if (promoted_bone.head-last_bone.head).length < MERGE_BONE_THRESHOLD:
                    promoted_bone.jiggle.mode = 'merge'
                elif promoted_bone.parent and (promoted_bone.head-promoted_bone.parent.head).length < MERGE_BONE_THRESHOLD:
                    promoted_bone.jiggle.mode = 'merge'
                else:
                    promoted_bone.jiggle.mode = 'normal'
                last_bone = promoted_bone
            promotion_queue.clear()
            bone.jiggle.mode = 'normal'
            last_jiggle_parent = bone
        elif not jiggle_enabled and last_jiggle_parent is not None:
            promotion_queue.append(bone)

        if len(bone.children) == 0:
            promotion_queue.clear()

        for child in bone.children:
            jiggle_count += visit(child, last_jiggle_parent, promotion_queue.copy())
        if jiggle_enabled and not is_jiggle_root:
            if jiggle_count == 0:
                bone.jiggle.mode = 'tip'
            jiggle_count += 1
        if jiggle_count == 0:
            if bone.jiggle.mode == 'root':
                bone.jiggle.mode = 'solo'
            elif bone.jiggle.mode == 'normal':
                bone.jiggle.mode = 'tip'
        return jiggle_count

    bones = obj.pose.bones
    for bone in bones:
        bone.jiggle.mode = 'none'
    root_bones = [b for b in bones if b.parent is None]
    for bone in root_bones:
        visit(bone, None, [])

@persistent
def jiggle_file_load_post(_):
    _jiggle_globals.clear_per_object_caches()

def update_nested_jiggle_prop(self,context,prop): 
    global _jiggle_globals
    if _jiggle_globals.propagating_props:
        return
    selected_pose_bones = context.selected_pose_bones if context.mode == 'POSE' else None
    propagate = should_propagate_jiggle_props(context)
    if prop != 'enable' and (not propagate or selected_pose_bones is None):
        return

    if prop == 'enable':
        target_bone = get_pose_bone_from_jiggle_settings(self)
        self.id_data.jiggle.enable = True
        if propagate and selected_pose_bones is not None:
            bones_to_update = list(selected_pose_bones)
        else:
            bones_to_update = []
        if target_bone is not None and target_bone not in bones_to_update:
            bones_to_update.append(target_bone)
    else:
        bones_to_update = list(selected_pose_bones)

    _jiggle_globals.propagating_props = True
    try:
        for b in bones_to_update:
            if getattr(b.jiggle,prop) == getattr(self,prop):
                continue
            setattr(b.jiggle, prop, getattr(self,prop))
        if prop == 'enable':
            mark_jiggle_tree(self.id_data)
            for b in bones_to_update:
                reset_bone(b)
    finally:
        _jiggle_globals.propagating_props = False

def get_jiggle_parent(b):
    p = b.parent
    if p and getattr(p.jiggle,'enable', False):
        return p
    return None

def billboard_circle(verts, center, radius, segments=8):
    rv3d = bpy.context.region_data
    view_matrix = rv3d.view_matrix
    inv_view = view_matrix.inverted()
    right = inv_view.col[0].xyz.normalized()
    up = inv_view.col[1].xyz.normalized()
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        dir_vec = math.cos(angle) * right + math.sin(angle) * up
        verts.append(center + dir_vec * radius)
        next_angle = 2 * math.pi * ((i + 1) % segments) / segments
        next_dir_vec = math.cos(next_angle) * right + math.sin(next_angle) * up
        verts.append(center + next_dir_vec * radius)

@persistent
def draw_callback():
    global _jiggle_globals
    jiggle = bpy.context.scene.jiggle
    if jiggle.debug: _jiggle_globals.profiler.enable()
    if not jiggle.enable:
        if jiggle.debug: _jiggle_globals.profiler.disable()
        return
    if not bpy.context.area or not any(space.type == 'VIEW_3D' and space.overlay.show_overlays for space in bpy.context.area.spaces):
        if jiggle.debug: _jiggle_globals.profiler.disable()
        return

    area_properties = _jiggle_globals.get_area_overlay_properties(bpy.context.area)
    do_pose = area_properties.overlay_pose
    do_simulation = area_properties.overlay_simulation

    if not do_pose and not do_simulation:
        if jiggle.debug: _jiggle_globals.profiler.disable()
        return

    virtual_particles = get_virtual_particles(bpy.context.scene)
    verts = []
    rest_pose_overlay_verts = []
    for particle in virtual_particles:
        if particle.parent and particle.bone:
            rest_pose_overlay_verts.append(particle.parent.rest_pose_position)
            rest_pose_overlay_verts.append(particle.rest_pose_position)
            verts.append(particle.parent.position)
            verts.append(particle.position)
            local_radius = particle.jiggle_settings.collision_radius
            bone_matrix_world = particle.bone.id_data.matrix_world @ particle.bone.matrix
            world_radius = sum(bone_matrix_world.to_scale()) / 3.0 * local_radius
            billboard_circle(verts, particle.position, world_radius)
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader.bind()

    if do_pose:
        batch1 = batch_for_shader(shader, 'LINES', {"pos": rest_pose_overlay_verts})
        shader.uniform_float("color", (0.10196078431372549, 1, 0.10196078431372549, 1))
        batch1.draw(shader)

    if do_simulation:
        batch2 = batch_for_shader(shader, 'LINES', {"pos": verts})
        shader.uniform_float("color", (0.29411764705882354, 0, 0.5725490196078431, 1))
        batch2.draw(shader)
    if jiggle.debug: _jiggle_globals.profiler.disable()
        
def jiggle_simulate(scene, depsgraph, virtual_particles, framecount):
    dt = scene.render.fps_base / scene.render.fps
    dt2 = dt*dt

    # Get wind settings
    wind_enabled = scene.jiggle.enable_wind
    wind_direction = Vector(scene.jiggle.wind_direction).normalized() if scene.jiggle.wind_direction.length > 0 else Vector((1, 0, 0))
    wind_speed = scene.jiggle.wind_speed
    turbulence_scale = scene.jiggle.wind_turbulence_scale
    evolution_speed = scene.jiggle.wind_evolution_speed

    for frame_step in range(framecount):
        # Calculate evolution value for 4D noise (changes over time)
        evolution = (scene.frame_current + frame_step) * evolution_speed if evolution_speed > 0 else 0

        for particle in virtual_particles:
            # Calculate wind force at particle position
            if wind_enabled and wind_speed > 0:
                wind_force = get_wind_force(particle.position, wind_direction, wind_speed, turbulence_scale, evolution)
            else:
                wind_force = ZERO_VEC

            particle.verlet_integrate(dt2, scene.gravity, wind_force)
        for particle in virtual_particles:
            particle.constrain(depsgraph)
        for particle in virtual_particles:
            particle.finish_step()
    for particle in virtual_particles:
        particle.apply_pose()
        particle.write()

@persistent
def jiggle_playback_start(scene):
    global _jiggle_globals
    _jiggle_globals.is_animation_playing = True

@persistent
def jiggle_playback_end(scene):
    global _jiggle_globals
    _jiggle_globals.is_animation_playing = False

@persistent                
def jiggle_post(scene,depsgraph):
    global _jiggle_globals
    if _jiggle_globals.jiggle_baking:
        if (scene.name_full != _jiggle_globals.bake_scene_name or depsgraph.view_layer.name != _jiggle_globals.bake_view_layer_name):
            return
    _jiggle_globals.clear_per_frame_caches()
    physics_resetting = _jiggle_globals.physics_resetting
    jiggle_scene_virtual_point_cache = _jiggle_globals.jiggle_scene_virtual_point_cache
    profiler = _jiggle_globals.profiler
    is_rendering = _jiggle_globals.is_rendering

    if physics_resetting:
        return
    objects = scene.objects
    jiggle = scene.jiggle

    if not jiggle.enable or is_rendering or (not scene.jiggle.simulate_during_scrub and not _jiggle_globals.is_animation_playing and not _jiggle_globals.jiggle_baking):
        return

    if jiggle.debug: profiler.enable()

    lastframe = jiggle.lastframe

    if (lastframe == scene.frame_current):
        try:
            virtual_particles = get_virtual_particles(scene)
        except KeyError:
            jiggle_reset(bpy.context)
            if jiggle.debug: profiler.disable()
            return
        for particle in virtual_particles:
            particle.apply_pose()
        if jiggle.debug: profiler.disable()
        return

    frame_start, frame_end, frame_current = scene.frame_start, scene.frame_end, scene.frame_current
    frame_is_preroll = _jiggle_globals.is_preroll
    frame_loop = jiggle.loop

    if (frame_current == frame_start) and not frame_loop and not frame_is_preroll:
        jiggle_reset(bpy.context)
        if jiggle.debug: profiler.disable()
        return

    if frame_current >= lastframe:
        frames_elapsed = frame_current - lastframe
    else:
        e1 = (frame_end - lastframe) + (frame_current - frame_start) + 1
        e2 = lastframe - frame_current
        frames_elapsed = min(e1,e2)

    if frames_elapsed > 4 or frame_is_preroll:
        frames_elapsed = 1

    jiggle.lastframe = frame_current
    accumulatedFrames = frames_elapsed

    try:
        virtual_particles = get_virtual_particles(scene)
    except KeyError:
        jiggle_reset(bpy.context)
        if jiggle.debug: profiler.disable()
        return

    jiggle_simulate(scene, depsgraph, virtual_particles, accumulatedFrames)

    if jiggle.debug: profiler.disable()

def collider_poll(self, object):
    return object.type == 'MESH' or object.type == 'EMPTY'

@persistent        
def jiggle_render_pre(scene):
    global _jiggle_globals
    _jiggle_globals.is_rendering = True
    
@persistent
def jiggle_render_post(scene):
    global _jiggle_globals
    _jiggle_globals.is_rendering = False
    
@persistent
def jiggle_render_cancel(scene):
    global _jiggle_globals
    _jiggle_globals.is_rendering = False

class ARMATURE_OT_JiggleCopy(Operator):
    """Copy active jiggle settings to selected bones"""
    bl_idname = "armature.jiggle_copy"
    bl_label = "Copy Settings to Selected"
    bl_options = {'UNDO'}
    
    @classmethod
    def poll(cls,context):
        return context.mode in ['POSE'] and context.active_pose_bone and (len(context.selected_pose_bones)>1) and getattr(context.active_pose_bone.jiggle, "enable", False)
    
    def execute(self,context):
        bone = context.active_pose_bone
        for other_bone in context.selected_pose_bones:
            if other_bone == bone: continue
            other_bone.jiggle.enable = bone.jiggle.enable
            other_bone.jiggle.collider_type = bone.jiggle.collider_type
            other_bone.jiggle.collider = bone.jiggle.collider
            other_bone.jiggle.collider_collection = bone.jiggle.collider_collection
            other_bone.jiggle_collision_radius = bone.jiggle_collision_radius
            other_bone.jiggle_root_elasticity = bone.jiggle_root_elasticity
            other_bone.jiggle_angle_elasticity = bone.jiggle_angle_elasticity
            other_bone.jiggle_length_elasticity = bone.jiggle_length_elasticity
            other_bone.jiggle_elasticity_soften = bone.jiggle_elasticity_soften
            other_bone.jiggle_gravity = bone.jiggle_gravity
            other_bone.jiggle_blend = bone.jiggle_blend
            other_bone.jiggle_air_drag = bone.jiggle_air_drag
            other_bone.jiggle_friction = bone.jiggle_friction
        return {'FINISHED'}

def jiggle_reset(context):
    global _jiggle_globals
    _jiggle_globals.clear_per_object_caches()
    _jiggle_globals.clear_per_frame_caches()
    jiggle_objs = [obj for obj in context.scene.objects if obj.type == 'ARMATURE' and obj.jiggle.enable and not obj.jiggle.mute]
    for ob in jiggle_objs:
        mark_jiggle_tree(ob)
        for bone in ob.pose.bones:
            reset_bone(bone)
    context.scene.jiggle.lastframe = context.scene.frame_current

class SCENE_OT_JiggleToggleProfiler(Operator):
    """Toggle the jiggle profiler"""
    bl_idname = "scene.jiggle_toggle_profiler"
    bl_label = "Toggle Jiggle Profiler"
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable
    
    def execute(self,context):
        context.scene.jiggle.debug = not context.scene.jiggle.debug
        context.area.tag_redraw()
        return {'FINISHED'}

class VIEW3D_OT_JiggleTogglePoseOverlay(Operator):
    """Toggle the detected rest pose overlay"""
    bl_idname = "view3d.jiggle_toggle_pose_overlay"
    bl_label = "Toggle Jiggle Rest Pose Overlay"
    
    @classmethod
    def poll(cls,context):
        return context.area.type == 'VIEW_3D' and len(context.area.spaces)>0
    
    def execute(self,context):
        global _jiggle_globals
        current = _jiggle_globals.get_area_overlay_properties(context.area)
        current.overlay_pose = not current.overlay_pose
        _jiggle_globals.update_overlay_draw_handler()
        context.area.tag_redraw()
        return {'FINISHED'}

class VIEW3D_OT_JiggleToggleSimulationOverlay(Operator):
    """Toggle the jiggle simulation overlay"""
    bl_idname = "view3d.jiggle_toggle_simulation_overlay"
    bl_label = "Toggle Jiggle Simulation Overlay"
    
    @classmethod
    def poll(cls,context):
        return context.area.type == 'VIEW_3D' and len(context.area.spaces)>0
    
    def execute(self,context):
        global _jiggle_globals
        current = _jiggle_globals.get_area_overlay_properties(context.area)
        current.overlay_simulation = not current.overlay_simulation
        _jiggle_globals.update_overlay_draw_handler()
        context.area.tag_redraw()
        return {'FINISHED'}

class SCENE_OT_JiggleReset(Operator):
    """Reset jiggle physics of scene, bone, or object depending on context"""
    bl_idname = "scene.jiggle_reset"
    bl_label = "Reset Physics"
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.mode in ['OBJECT', 'POSE']
    
    def execute(self,context):
        frame = context.scene.frame_current
        global _jiggle_globals
        _jiggle_globals.physics_resetting = True
        try:
            context.scene.frame_set(frame-1)
            jiggle_reset(context)
            context.scene.frame_set(frame)
        finally:
            _jiggle_globals.physics_resetting = False
        return {'FINISHED'}

class ANIM_OT_JiggleClearKeyframes(Operator):
    """Reset keyframes on jiggle parameters"""
    bl_idname = "anim.jiggle_clear_keyframes"
    bl_label = "Clear Parameter Keyframes"
    bl_description = "Remove keyframes from jiggle parameters on selected bones. This will not remove the jiggle settings themselves, just the keyframes that control them."
    bl_options = {'UNDO'}
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.mode in ['POSE'] and context.object and context.object.animation_data and context.object.animation_data.action
    
    def execute(self,context):
        action = context.object.animation_data.action
        for bone in context.selected_pose_bones:
            for prop in ['jiggle_root_elasticity', 'jiggle_angle_elasticity', 'jiggle_length_elasticity', 'jiggle_elasticity_soften', 'jiggle_gravity', 'jiggle_blend', 'jiggle_air_drag', 'jiggle_friction', 'jiggle_collision_radius']:
                data_path = f'pose.bones["{bone.name}"].{prop}'
                if bpy.app.version < (5, 0, 0):
                    fcurves_to_remove = [fc for fc in action.fcurves if fc.data_path == data_path]
                    for fc in fcurves_to_remove:
                        action.fcurves.remove(fc)
                else:
                    for layer in action.layers:
                        for strip in layer.strips:
                            if not hasattr(strip, "channelbags"):
                                continue
                            for channelbag in strip.channelbags:
                                for fcurve in list(channelbag.fcurves):
                                    if fcurve.data_path == data_path:
                                        channelbag.fcurves.remove(fcurve)
        return {'FINISHED'}

class SCENE_OT_JiggleProfile(Operator):
    """Prints the execution time of the top 20 functions to the System Console"""
    bl_idname = "scene.jiggle_profile"
    bl_label = "Print Profiling Information to Console"
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.scene.jiggle.debug
    
    def execute(self,context):
        global _jiggle_globals
        pstats.Stats(_jiggle_globals.profiler).sort_stats('cumulative').print_stats(20)
        _jiggle_globals.profiler.clear()
        return {'FINISHED'}

def jiggle_select(context):
    jiggle_objs = [obj for obj in context.scene.objects if obj.type == 'ARMATURE' and obj.jiggle.enable and not obj.jiggle.mute]
    for ob in jiggle_objs:
        jiggle_bones = [bone for bone in ob.pose.bones if getattr(bone.jiggle, 'enable', False)]
        for bone in jiggle_bones:
            if bpy.app.version < (5, 0, 0):
                bone.bone.select = True
            else:
                bone.select = True
    
class ARMATURE_OT_JiggleSelect(Operator):
    """Select jiggle bones on selected objects in pose mode"""
    bl_idname = "armature.jiggle_select"
    bl_label = "Select Enabled"
    bl_options = {'UNDO'}
    
    @classmethod
    def poll(cls,context):
        return context.mode in ['POSE']
    
    def execute(self,context):
        jiggle_select(context)
        return {'FINISHED'}


def _bake_has_unpreserved_action(context):
    obj = getattr(context, 'object', None)
    animation_data = getattr(obj, 'animation_data', None)
    return bool(
        animation_data and animation_data.action and
        not context.scene.jiggle.bake_overwrite and
        not context.scene.jiggle.bake_nla
    )


class ARMATURE_OT_JiggleBake(Operator):
    """Bake this object's visible jiggle bones to keyframes"""
    bl_idname = "armature.jiggle_bake"
    bl_label = "Bake Jiggle"
    bl_options = {'UNDO'}
    
    @classmethod
    def poll(cls,context):
        return context.object and context.mode == 'POSE' and context.object.type == 'ARMATURE' and context.object.jiggle.enable and not context.object.jiggle.mute and not context.object.jiggle.freeze and not _bake_has_unpreserved_action(context)
    
    # Modified ARMATURE_OT_JiggleBake.execute() method with debugging. This version applies optimizations earlier:
    def execute(self, context):
        global _jiggle_globals, _bake_debugger
        
        # Only start debug logging if enabled
        if context.scene.jiggle.bake_debug:
            _bake_debugger.start_logging()
            _bake_debugger.log(f"Starting bake for object: {context.object.name}")
        
        bone_collections = context.object.data.collections
        collection_visibility = {col.name: col.is_visible for col in bone_collections}
        collection_solo = {col.name: col.is_solo for col in bone_collections}

        # Store original states to restore later
        hidden_objects = []
        disabled_modifiers = []

        _jiggle_globals.bake_scene_name = context.scene.name_full
        _jiggle_globals.bake_view_layer_name = context.view_layer.name
        _jiggle_globals.jiggle_baking = True
        try:
            def push_nla():
                if context.scene.jiggle.bake_overwrite: return
                if not context.scene.jiggle.bake_nla: return
                if not context.object.animation_data: return
                if not context.object.animation_data.action: return
                action = context.object.animation_data.action
                track = context.object.animation_data.nla_tracks.new()
                track.name = action.name
                track.strips.new(action.name, int(action.frame_range[0]), action)
                
            push_nla()
            
            # Log scene state before optimization (only if debugging enabled)
            if context.scene.jiggle.bake_debug:
                visible_objects = [obj for obj in context.scene.objects if not obj.hide_viewport]
                _bake_debugger.log(f"Visible objects before optimization: {len(visible_objects)}")
                for obj in visible_objects:
                    active_modifiers = [mod for mod in obj.modifiers if mod.show_viewport]
                    if active_modifiers:
                        _bake_debugger.log(f"  {obj.name} ({obj.type}): {len(active_modifiers)} active modifiers")

            if context.scene.jiggle.bake_debug:
                optimization_state = 'enabled' if context.scene.jiggle.bake_optimize else 'disabled'
                _bake_debugger.log(f"Bake optimizations: {optimization_state}")

            if context.scene.jiggle.bake_optimize:
                # Get all collision objects that must remain functional
                collision_objects = set()
                for armature_obj in [o for o in context.scene.objects if o.type == 'ARMATURE']:
                    for bone in armature_obj.pose.bones:
                        if hasattr(bone, 'jiggle') and bone.jiggle.enable:
                            if bone.jiggle.collider_type == 'Object' and bone.jiggle.collider:
                                collision_objects.add(bone.jiggle.collider)
                            elif bone.jiggle.collider_type == 'Collection' and bone.jiggle.collider_collection:
                                for coll_obj in bone.jiggle.collider_collection.objects:
                                    collision_objects.add(coll_obj)

                if context.scene.jiggle.bake_debug:
                    _bake_debugger.log(f"Found {len(collision_objects)} collision objects")
                    for obj in collision_objects:
                        _bake_debugger.log(f"  Collision object: {obj.name} ({obj.type})")

                # Aggressively optimize the scene BEFORE preroll
                for obj in context.scene.objects:
                    # Keep armatures, empties, and collision objects visible
                    if obj.type in ['ARMATURE', 'EMPTY'] or obj in collision_objects:
                        # But still disable expensive modifiers on collision objects
                        if obj in collision_objects:
                            for modifier in obj.modifiers:
                                if modifier.type in ['NODES', 'SUBSURF', 'MULTIRES', 'FLUID', 'CLOTH', 'SOFT_BODY', 'OCEAN', 'DYNAMIC_PAINT']:
                                    if modifier.show_viewport:
                                        if context.scene.jiggle.bake_debug:
                                            _bake_debugger.log(f"Disabling modifier {modifier.name} on collision object {obj.name}")
                                        disabled_modifiers.append((obj, modifier))
                                        modifier.show_viewport = False
                        continue

                    # For everything else: disable modifiers first, then hide
                    else:
                        # Disable all modifiers on objects we're about to hide
                        for modifier in obj.modifiers:
                            if modifier.show_viewport:
                                disabled_modifiers.append((obj, modifier))
                                modifier.show_viewport = False

                        # Then hide the object
                        if not obj.hide_viewport:
                            hidden_objects.append(obj)
                            obj.hide_viewport = True

                # Log final scene state after early optimization (only if debugging enabled)
                if context.scene.jiggle.bake_debug:
                    final_visible_objects = [obj for obj in context.scene.objects if not obj.hide_viewport]
                    _bake_debugger.log(f"Visible objects after EARLY optimization: {len(final_visible_objects)}")
                    _bake_debugger.log(f"Hidden objects: {len(hidden_objects)}")
                    _bake_debugger.log(f"Disabled modifiers: {len(disabled_modifiers)}")
            elif context.scene.jiggle.bake_debug:
                _bake_debugger.log("Scene optimization disabled; leaving all objects and modifiers unchanged")
            
            if context.scene.use_preview_range:
                frame_start = context.scene.frame_preview_start
                frame_end = context.scene.frame_preview_end
            else:
                frame_start = context.scene.frame_start
                frame_end = context.scene.frame_end

            # Now do preroll with optimized scene
            duration = max(frame_end - frame_start, 1)
            _jiggle_globals.is_preroll = False

            for col in bone_collections:
                col.is_solo = False
                col.is_visible = True

            bpy.ops.pose.select_all(action='DESELECT')
            jiggle_select(context)
            jiggle_reset(context)
            if context.scene.jiggle.bake_debug:
                optimization_state = 'with' if context.scene.jiggle.bake_optimize else 'without'
                _bake_debugger.log(f"Starting preroll {optimization_state} scene optimizations...")
                
            if context.scene.jiggle.loop:
                for preroll in reversed(range(context.scene.jiggle.preroll)):
                    frame = frame_end - (preroll%duration)
                    context.scene.frame_set(frame)
                    _jiggle_globals.is_preroll = True
            else:
                context.scene.frame_set(frame_start)
                _jiggle_globals.is_preroll = True
                virtual_particles = get_virtual_particles(context.scene)
                jiggle_simulate(context.scene, context.evaluated_depsgraph_get(), virtual_particles, context.scene.jiggle.preroll)
            
            if context.scene.jiggle.bake_debug:
                _bake_debugger.log("Preroll completed, starting actual bake...")
            
            # Bake phase
            
            if context.scene.jiggle.bake_debug:
                _bake_debugger.log(f"Baking frames {frame_start} to {frame_end}")
                _bake_debugger.log("Starting bpy.ops.nla.bake()...")
                bake_start_time = time.time()
            
            # Use the original NLA baking with already-optimized scene
            if bpy.app.version >= (5, 0, 0):
                bpy.ops.nla.bake(frame_start = frame_start,
                                frame_end = frame_end,
                                only_selected = True,
                                visual_keying = True,
                                use_current_action = context.scene.jiggle.bake_overwrite,
                                bake_types={'POSE'},
                                channel_types={'LOCATION','ROTATION','SCALE'})
            else:
                bpy.ops.nla.bake(frame_start = frame_start,
                                frame_end = frame_end,
                                only_selected = True,
                                visual_keying = True,
                                use_current_action = context.scene.jiggle.bake_overwrite,
                                bake_types={'POSE'})

            
            if context.scene.jiggle.bake_debug:
                bake_duration = time.time() - bake_start_time
                _bake_debugger.log(f"bpy.ops.nla.bake() completed in {bake_duration:.3f}s")
            
            _jiggle_globals.is_preroll = False
            context.object.jiggle.freeze = True
            
            if not context.scene.jiggle.bake_overwrite:
                if context.object.animation_data and context.object.animation_data.action:
                    context.object.animation_data.action.name = f'{context.object.name}JiggleBake'
            
        finally:
            # Restore scene state
            if context.scene.jiggle.bake_debug:
                _bake_debugger.log("Restoring scene state...")
                
            for obj in hidden_objects:
                obj.hide_viewport = False
            
            for obj, modifier in disabled_modifiers:
                modifier.show_viewport = True
                
            for col in bone_collections:
                col.is_solo = collection_solo[col.name]
                col.is_visible = collection_visibility[col.name]
            _jiggle_globals.jiggle_baking = False
            _jiggle_globals.bake_scene_name = None
            _jiggle_globals.bake_view_layer_name = None
            
            # Generate and save debug report (only if debugging enabled)
            if context.scene.jiggle.bake_debug:
                _bake_debugger.log("=== BAKE COMPLETE ===")
                text_block = _bake_debugger.save_to_text_block()
                _bake_debugger.log(f"Debug report saved to text block: {text_block.name}")
        
        return {'FINISHED'}


class JigglePanel:
    bl_category = 'Jiggle Physics'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    
    @classmethod
    def poll(cls,context):
        return context.object

class JIGGLE_PT_Settings(JigglePanel, Panel):
    bl_label = "Jiggle Physics"

    def draw_header(self,context):
        JIGGLE_PT_JiggleBonePresets.draw_panel_header(self.layout)
        
    def draw(self,context):
        row = self.layout.row()

        icon = 'HIDE_ON' if not context.scene.jiggle.enable else 'SCENE_DATA'
        row.prop(context.scene.jiggle, "enable", icon=icon, text="",emboss=False)
        if not context.scene.jiggle.enable:
            row.label(text='Scene muted.')
            return
        if not context.object.type == 'ARMATURE':
            row.label(text = ' Select armature.')
            return
        if context.object.jiggle.freeze:
            row.prop(context.object.jiggle,'freeze',icon='FREEZE',icon_only=True,emboss=False)
            row.label(text = 'Jiggle Frozen after Bake.')
            return
        icon = 'HIDE_ON' if context.object.jiggle.mute else 'ARMATURE_DATA'
        row.prop(context.object.jiggle,'mute',icon=icon,icon_only=True,invert_checkbox=True,emboss=False)
        if context.object.jiggle.mute:
            row.label(text='Armature muted.')
            return
        if not context.active_pose_bone:
            row.label(text = ' Select pose bone.')
            return
        self.layout.row().prop(context.scene.jiggle, 'propagate_bone_settings', text='Auto-Propagate Property Changes')


class JIGGLE_OT_bone_connected_disable(Operator):
    bl_idname = "armature.jiggle_bone_connected_disable"
    bl_label = "Disconnect Selected Bones"
    bl_description = "Connected bones ignore length elasticity, preventing them from stretching. Click this button to automatically fix"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls,context):
        return context.object and context.active_pose_bone

    def execute(self, context):
        obj = context.object
        previous_mode = obj.mode
        bpy.ops.object.mode_set(mode='EDIT')
        for pose_bone in obj.pose.bones:
            if bpy.app.version < (5, 0, 0):
                if not pose_bone.bone.select:
                    continue
            else:
                if not pose_bone.select:
                    continue
            edit_bone = obj.data.edit_bones.get(pose_bone.name)
            if edit_bone is None:
                continue
            if edit_bone.parent:
                edit_bone.use_connect = False

        bpy.ops.object.mode_set(mode=previous_mode)
        return {'FINISHED'}

class JIGGLE_OT_bone_constraints_disable(Operator):
    bl_idname = "armature.jiggle_bone_constraints_disable"
    bl_label = "Disable Constraints"
    bl_description = "Constraints are applied after jiggle, which can cause strange behavior. Click this button to automatically disable constraints on selected bones"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls,context):
        return context.object and context.active_pose_bone

    def execute(self, context):
        obj = context.object
        for pose_bone in obj.pose.bones:
            if bpy.app.version < (5, 0, 0):
                if not pose_bone.bone.select:
                    continue
            else:
                if not pose_bone.select:
                    continue
            for constraint in pose_bone.constraints:
                constraint.enabled = False
        return {'FINISHED'}

class JIGGLE_PT_NoKeyframesWarning(JigglePanel,Panel):
    bl_label = ''
    bl_parent_id = 'JIGGLE_PT_Settings'
    bl_options = {'HEADER_LAYOUT_EXPAND'}
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.object and not context.object.jiggle.mute and context.active_pose_bone and context.active_pose_bone.jiggle.enable and not is_bone_animated(context.active_pose_bone.id_data, context.active_pose_bone.name)
    
    def draw_header(self,context):
        row=self.layout.row(align=True)
        row.label(text='Incomplete Transform Keyframes', icon='ERROR')
    
    def draw(self,context):
        box = self.layout.box()
        box.label(text='Location, rotation, and scale keyframes are required to define the rest pose.')
        box.label(text=f'You can safely ignore this if you are using actions in the NLA.')

class JIGGLE_PT_BoneConstraintsWarning(JigglePanel,Panel):
    bl_label = ''
    bl_parent_id = 'JIGGLE_PT_Settings'
    bl_options = {'HEADER_LAYOUT_EXPAND'}
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.object and not context.object.jiggle.mute and context.active_pose_bone and context.active_pose_bone.jiggle.enable and any(c.enabled for c in context.active_pose_bone.constraints)
    
    def draw_header(self,context):
        row=self.layout.row(align=True)
        row.label(text='Bone Constraints Detected', icon='ERROR')
    
    def draw(self,context):
        box = self.layout.box()
        box.label(text=f'Bone constraints are applied after jiggle, which can cause strange behavior.')
        box.label(text=f'Be weary that using constraints in place of parenting can also cause the jiggle pose to not work as intended.')
        box.label(text=f'Click the button below to automatically disable constraints on selected bones.')
        box.label(text=f'You can safely ignore this if you are intending to constrain the jiggle pose.')
        self.layout.operator(JIGGLE_OT_bone_constraints_disable.bl_idname, text='Disable Constraints on Selected Bones')

class JIGGLE_PT_ConnectedBonesWarning(JigglePanel,Panel):
    bl_label = ''
    bl_parent_id = 'JIGGLE_PT_Settings'
    bl_options = {'HEADER_LAYOUT_EXPAND'}
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.object and not context.object.jiggle.mute and context.active_pose_bone and context.active_pose_bone.jiggle.enable and any(bone.bone.use_connect for bone in context.selected_pose_bones)
    
    def draw_header(self,context):
        row=self.layout.row(align=True)
        row.label(text='Connected Bones Detected', icon='ERROR')
    
    def draw(self,context):
        box = self.layout.box()
        box.label(text=f'Bones that are connected cannot be translated, preventing them from stretching.')
        box.label(text=f'This makes them ignore length elasticity.')
        box.label(text=f'You can safely ignore this if stretchiness is not desired.')
        self.layout.operator(JIGGLE_OT_bone_connected_disable.bl_idname, text='Disconnect Selected Bones')


class JIGGLE_PT_FrameSkippingEnabledWarning(JigglePanel,Panel):
    bl_label = ''
    bl_parent_id = 'JIGGLE_PT_Settings'
    bl_options = {'HEADER_LAYOUT_EXPAND'}

    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.scene.sync_mode == 'FRAME_DROP'
    
    def draw_header(self,context):
        row=self.layout.row(align=True)
        row.label(text='Frame Dropping Detected', icon='ERROR')
    
    def draw(self,context):
        box = self.layout.box()
        box.label(text=f'Playback set to Frame Dropping can cause the preview to be inaccurate.')
        box.label(text=f'Bakes will look very different.')

class JIGGLE_PT_MeshCollisionWarning(JigglePanel,Panel):
    bl_label = ''
    bl_parent_id = 'JIGGLE_PT_Settings'
    bl_options = {'HEADER_LAYOUT_EXPAND'}
    
    @classmethod
    def poll(cls,context):
        if not context.scene.jiggle.enable or not context.object or context.object.jiggle.mute or not context.active_pose_bone or not context.active_pose_bone.jiggle.enable:
            return False
        if context.active_pose_bone.jiggle.collider_type == 'Object':
            collider = context.active_pose_bone.jiggle.collider
            if collider and collider.type == 'MESH':
                return True
        elif context.active_pose_bone.jiggle.collider_type == 'Collection':
            collider_collection = context.active_pose_bone.jiggle.collider_collection
            if collider_collection:
                for collider in collider_collection.objects:
                    if collider.type == 'MESH':
                        return True
        return False
    
    def draw_header(self,context):
        row=self.layout.row(align=True)
        row.label(text='Mesh Collision Detected', icon='ERROR')
    
    def draw(self,context):
        box = self.layout.box()
        box.label(text=f'Meshes are not convex, making them inoptimal for collisions.')
        box.label(text=f'Please use scaled Empty spheres instead (Add -> Empty -> Sphere)')

class JIGGLE_PT_Bone(JigglePanel,Panel):
    bl_label = ''
    bl_parent_id = 'JIGGLE_PT_Settings'
    bl_options = {'HEADER_LAYOUT_EXPAND'}
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.object and not context.object.jiggle.mute and context.active_pose_bone
    
    def draw_header(self,context):
        row=self.layout.row(align=True)
        row.prop(context.active_pose_bone.jiggle, 'enable')
    
    def draw(self,context):
        b = context.active_pose_bone
        if not b.jiggle.enable: return
    
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        
        def drawprops(layout,b,props):
            for p in props:
                layout.prop(b, p)
        
        col = layout.column(align=True)
        if b.jiggle.mode == 'root' or b.jiggle.mode == 'solo':
            drawprops(col,b,['jiggle_root_elasticity', 'jiggle_angle_elasticity', 'jiggle_length_elasticity', 'jiggle_elasticity_soften', 'jiggle_gravity', 'jiggle_blend', 'jiggle_air_drag', 'jiggle_friction'])
        else:
            drawprops(col,b,['jiggle_angle_elasticity', 'jiggle_length_elasticity', 'jiggle_elasticity_soften', 'jiggle_gravity', 'jiggle_blend', 'jiggle_air_drag', 'jiggle_friction'])
        col.separator()
        collision = False
        col.prop(b.jiggle, 'collider_type', text='Collisions')
        if b.jiggle.collider_type == 'Object':
            row = col.row(align=True)
            row.prop_search(b.jiggle, 'collider', context.scene, 'objects',text=' ')
            if b.jiggle.collider:
                if b.jiggle.collider:
                    collision = True
                else:
                    row.label(text='',icon='UNLINKED')
        else:
            row = col.row(align=True)
            row.prop_search(b.jiggle, 'collider_collection', bpy.data, 'collections', text=' ')
            if b.jiggle.collider_collection:
                if b.jiggle.collider_collection in context.scene.collection.children_recursive:
                    collision = True
                else:
                    row.label(text='',icon='UNLINKED')
            
        col = layout.column(align=True)
        drawprops(col,b,['jiggle_collision_radius'])
        layout.operator(ANIM_OT_JiggleClearKeyframes.bl_idname)

class JIGGLE_PT_Utilities(JigglePanel,Panel):
    bl_label = 'Global Jiggle Utilities'
    bl_parent_id = 'JIGGLE_PT_Settings'
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable

    def draw(self,context):
        layout = self.layout
        layout.use_property_split=True
        layout.use_property_decorate=False
        col = layout.column(align=True)
        if context.object.jiggle.enable and context.mode == 'POSE':
            col.operator(ARMATURE_OT_JiggleCopy.bl_idname)
            col.operator(ARMATURE_OT_JiggleSelect.bl_idname)
        col.operator(SCENE_OT_JiggleReset.bl_idname)
        if context.scene.jiggle.debug: col.operator('scene.jiggle_profile')
        layout.prop(context.scene.jiggle, 'loop')
        layout.prop(context.scene.jiggle, 'simulate_during_scrub')

class JIGGLE_PT_Debug(JigglePanel,Panel):
    bl_label = 'Debug'
    bl_parent_id = 'JIGGLE_PT_Utilities'
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable

    def draw(self,context):
        layout = self.layout
        layout.use_property_split=True
        layout.use_property_decorate=False
        col = layout.column(align=True)
        col.prop(context.scene.jiggle, 'bake_debug')
        col.prop(context.window_manager, 'jiggle_show_rest_pose')
        col.prop(context.window_manager, 'jiggle_show_simulation')

class JIGGLE_PT_Wind(JigglePanel,Panel):
    bl_label = 'Wind Force'
    bl_parent_id = 'JIGGLE_PT_Utilities'
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable

    def draw_header(self,context):
        self.layout.prop(context.scene.jiggle, 'enable_wind', text='')

    def draw(self,context):
        layout = self.layout
        layout.use_property_split=True
        layout.use_property_decorate=False

        jiggle = context.scene.jiggle
        layout.enabled = jiggle.enable_wind

        col = layout.column(align=True)
        col.prop(jiggle, 'wind_direction')
        col.prop(jiggle, 'wind_speed')
        col.separator()
        col.prop(jiggle, 'wind_turbulence_scale')
        col.prop(jiggle, 'wind_evolution_speed')
        
class JIGGLE_PT_Bake(JigglePanel,Panel):
    bl_label = 'Bake Jiggle'
    bl_parent_id = 'JIGGLE_PT_Utilities'
    bl_options = {"DEFAULT_CLOSED"}
    
    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.object.jiggle.enable and context.mode == 'POSE'
    
    def draw(self,context):
        layout = self.layout
        layout.use_property_split=True
        layout.use_property_decorate=False
        jiggle = context.scene.jiggle
        layout.prop(jiggle, 'preroll')
        layout.prop(jiggle, 'bake_optimize')
        layout.prop(jiggle, 'bake_overwrite')
        layout.prop(jiggle, 'bake_nla')
        has_unpreserved_action = _bake_has_unpreserved_action(context)
        is_frozen = context.object.jiggle.freeze
        if is_frozen:
            layout.label(text='This armature has jiggles frozen.', icon='ERROR')
            layout.label(text='Unfreeze it with the freeze icon at the top before baking again.')
        if has_unpreserved_action:
            layout.label(text='Active Action would be overwritten by baking.', icon='ERROR')
            layout.label(text='Enable Current Action to NLA or push the action onto the NLA stack.')
        bake_row = layout.row()
        bake_row.enabled = not is_frozen and not has_unpreserved_action
        bake_row.operator('armature.jiggle_bake')

class JIGGLE_PT_JiggleBonePresets(PresetPanel, Panel):
    bl_label = "Jiggle Bone Presets"
    preset_subdir = "jigglebones"
    preset_operator = "script.execute_preset"
    preset_add_operator = "armature.add_jigglebone_preset"

class JIGGLE_MT_JiggleBonePresets(Menu):
    bl_label = 'Jiggle Bone Presets'
    preset_subdir = 'jigglebones'
    preset_operator = 'script.execute_preset'
    draw = Menu.draw_preset

class JIGGLE_OT_AddJiggleBonePreset(AddPresetBase, Operator):
    """Saves or removes the current jiggle bone settings on the active bone as a preset."""
    bl_idname = 'armature.add_jigglebone_preset'
    bl_label = 'Add/Remove Jiggle Bone preset'
    preset_menu = 'JIGGLE_MT_JiggleBonePresets'
    bl_options = {'UNDO', 'REGISTER'}

    @classmethod
    def poll(cls,context):
        return context.scene.jiggle.enable and context.object and context.object.jiggle.enable and context.mode == 'POSE' and context.active_pose_bone and context.active_pose_bone.jiggle.enable

    # Common variable used for all preset values
    preset_defines = [
        'b = bpy.context.active_pose_bone',
    ]

    preset_values = [
        'b.jiggle_root_elasticity',
        'b.jiggle_angle_elasticity',
        'b.jiggle_length_elasticity',
        'b.jiggle_elasticity_soften',
        'b.jiggle_gravity',
        'b.jiggle_blend',
        'b.jiggle_air_drag',
        'b.jiggle_friction',
    ]

    # Directory to store the presets
    preset_subdir = 'jigglebones'

class JiggleBone(PropertyGroup):
    position0: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})
    position_last0: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})
    rest_pose_position0: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})

    position1: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})
    position_last1: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})
    rest_pose_position1: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})

    position2: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})
    position_last2: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})
    rest_pose_position2: FloatVectorProperty(subtype='TRANSLATION', override={'LIBRARY_OVERRIDABLE'})

    enable: BoolProperty(
        name = 'Enable Bone Jiggle',
        description = "Enable jiggle on this bone", default = False,
        override={'LIBRARY_OVERRIDABLE'},
        options={'HIDDEN'},
        update=lambda s, c: update_nested_jiggle_prop(s, c, 'enable')
    )
    mode: EnumProperty(
        name='Jiggle Mode',
        items=[('none','None','Not jiggled, and contains no jiggle bone children'),
               ('root','Root','A root jiggle bone'),
               ('solo','Solo','A bone without jiggled children or parents'),
               ('merge','Merge','Ignore this bone, but within its children is a jiggle bone'),
               ('normal','Normal','User-driven jiggle'),
               ('tip', 'Tip', 'A tip jiggle bone, needing a forward projected particle, contains no jiggle bone children')],
        override={'LIBRARY_OVERRIDABLE'},
        options={'HIDDEN'},
    )
    collider_type: EnumProperty(
        name='Collider Type',
        items=[('Object','Object','Collide with a selected mesh'),('Collection','Collection','Collide with all meshes in selected collection')],
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_nested_jiggle_prop(s, c, 'collider_type')
    )
    collider: PointerProperty(
        name='Collider Object', 
        description='Mesh object to collide with', 
        type=Object, 
        poll = collider_poll, 
        override={'LIBRARY_OVERRIDABLE'}, 
        update=lambda s, c: update_nested_jiggle_prop(s, c, 'collider')
    )
    collider_collection: PointerProperty(
        name = 'Collider Collection', 
        description='Collection to collide with', 
        type=Collection, 
        override={'LIBRARY_OVERRIDABLE'}, 
        update=lambda s, c: update_nested_jiggle_prop(s, c, 'collider_collection')
    )
    
def _bake_overwrite_update(self, context):
    if self.bake_overwrite:
        self.bake_nla = False


def _bake_nla_update(self, context):
    if self.bake_nla:
        self.bake_overwrite = False


class JiggleScene(PropertyGroup):
    lastframe: IntProperty()
    loop: BoolProperty(name='Loop Physics', description='Physics continues as timeline loops', default=False)
    preroll: IntProperty(name = 'Preroll', description='Frames to run simulation before bake', min=0, default=80)
    bake_optimize: BoolProperty(
        name='Optimize Scene During Bake',
        description='Hide unrelated objects and disable expensive modifiers while baking to improve performance',
        default=True,
    )
    bake_overwrite: BoolProperty(
        name='Overwrite Current Action',
        description='Bake jiggle into the current active action, instead of creating a new one.',
        default=False,
        update=_bake_overwrite_update,
    )
    bake_nla: BoolProperty(
        name='Current Action to NLA',
        description='Move existing animation on the armature into an NLA strip, to prevent it from being lost, and to incorporate it into the jiggle simulation.',
        default=False,
        update=_bake_nla_update,
    )
    bake_debug: BoolProperty(
        name='Enable Bake Debugging', 
        description='Enable detailed logging during bake process. Creates a text block with performance analysis', 
        default = False,
    )
    enable: BoolProperty(
        name = 'Enable Scene',
        description = 'Enable jiggle on this scene',
        default = False,
        override={'LIBRARY_OVERRIDABLE'},
    )
    propagate_bone_settings: BoolProperty(
        name = 'Propagate Changes to Selected Bones',
        description = 'Apply changed jiggle settings to all selected pose bones. With this disabled you can hold ALT while changing properties to use the standard built-in way to multi-edit.',
        default = True,
        override={'LIBRARY_OVERRIDABLE'},
    )
    debug: BoolProperty(
        name = 'Enable debug',
        description = 'Enable profiling and debug features',
        default = False,
        override={'LIBRARY_OVERRIDABLE'},
    )
    simulate_during_scrub: BoolProperty(
        name = 'Simulate During Scrub',
        description = 'Simulate jiggle physics while scrubbing the timeline',
        default = False,
        override={'LIBRARY_OVERRIDABLE'},
    )

    # Wind settings
    enable_wind: BoolProperty(
        name = 'Enable Wind',
        description = 'Enable wind force affecting jiggle physics',
        default = False,
        override={'LIBRARY_OVERRIDABLE'},
    )
    wind_direction: FloatVectorProperty(
        name = 'Wind Direction',
        description = 'Direction of the wind in world space',
        default = (1.0, 0.0, 0.0),
        subtype = 'DIRECTION',
        override={'LIBRARY_OVERRIDABLE'},
    )
    wind_speed: FloatProperty(
        name = 'Wind Speed',
        description = 'Base speed/strength of the wind',
        default = 0.5,
        min = 0.0,
        soft_max = 10.0,
        override={'LIBRARY_OVERRIDABLE'},
    )
    wind_turbulence_scale: FloatProperty(
        name = 'Turbulence Scale',
        description = 'Scale of the wind turbulence noise field (larger = smoother, more gradual changes)',
        default = 2.0,
        min = 0,
        soft_max = 10.0,
        override={'LIBRARY_OVERRIDABLE'},
    )
    wind_evolution_speed: FloatProperty(
        name = 'Evolution Speed',
        description = 'Speed at which the wind pattern evolves over time (4D noise)',
        default = 0.1,
        min = 0.0,
        soft_max = 1.0,
        override={'LIBRARY_OVERRIDABLE'},
    )

class JiggleObject(PropertyGroup):
    enable: BoolProperty(
        name = 'Enable Armature',
        description = 'Enable jiggle on this armature',
        default = False,
        options={'HIDDEN'},
        override={'LIBRARY_OVERRIDABLE'}
    )
    mute: BoolProperty(
        name = 'Mute Armature',
        description = 'Mute jiggle on this armature',
        default = False,
        override={'LIBRARY_OVERRIDABLE'},
    )
    freeze: BoolProperty(
        name = 'Freeze Jiggle',
        description = 'Jiggle Calculation frozen after baking',
        default = False,
        override={'LIBRARY_OVERRIDABLE'}
    )

def register():
    # Registers presets from the addon/presets folder, doesn't need /presets
    bpy.utils.register_preset_path(os.path.dirname(__file__))
    bpy.types.WindowManager.jiggle_show_rest_pose = BoolProperty(
        name='Show Rest Pose Overlay',
        get=get_show_rest_pose,
        set=set_show_rest_pose,
    )
    bpy.types.WindowManager.jiggle_show_simulation = BoolProperty(
        name='Show Simulation Overlay',
        get=get_show_simulation,
        set=set_show_simulation,
    )
    # These properties are strictly animatable properties, as nested properties cannot be animated on pose bones.
    PoseBone.jiggle_angle_elasticity = FloatProperty(
        name = 'Angle Elasticity',
        description = 'Spring angle stiffness, higher means more rigid. Also has a small effect on the bone length',
        min = 0,
        default = 0.6,
        max = 1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_angle_elasticity')
    )
    PoseBone.jiggle_length_elasticity = FloatProperty(
        name = 'Length Elasticity',
        description = 'Spring length stiffness, higher means more rigid to tension',
        min = 0,
        default = 0.8,
        max=1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_length_elasticity')
    )
    PoseBone.jiggle_root_elasticity = FloatProperty(
        name = 'Root Elasticity',
        description = 'Elasticity of the root bone, higher means more rigid to tension',
        min = 0,
        default = 0.8,
        max=1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_root_elasticity')
    )
    PoseBone.jiggle_elasticity_soften = FloatProperty(
        name = 'Elasticity Soften',
        description = 'Weakens the elasticity of the bone when its closer to the target pose. Higher means more like a free-rolling-ball-socket',
        min = 0,
        default = 0,
        max=1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_elasticity_soften')
    )
    PoseBone.jiggle_gravity = FloatProperty(
        name = 'Gravity',
        description = 'Multiplier for scene gravity',
        default = 1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_gravity')
    )
    PoseBone.jiggle_blend = FloatProperty(
        name = 'Blend',
        description = 'jiggle blend, 0 means no jiggle, 1 means full jiggle',
        min = 0,
        default = 1,
        max = 1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_blend')
    )
    PoseBone.jiggle_air_drag = FloatProperty(
        name = 'Air Drag',
        description = 'How much the bone is slowed down by air, higher means more drag',
        min = 0,
        default = 0,
        max = 1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_air_drag')
    )
    PoseBone.jiggle_friction = FloatProperty(
        name = 'Friction',
        description = 'Internal friction, higher means return to rest quicker',
        min = 0,
        default = 0.1,
        max = 1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_friction')
    )
    PoseBone.jiggle_collision_radius = FloatProperty(
        name = 'Collision Radius',
        description = 'Collision radius for use in collision detection and depenetration.',
        min = 0,
        default = 0.1,
        override={'LIBRARY_OVERRIDABLE'},
        update=lambda s, c: update_pose_bone_jiggle_prop(s, c, 'jiggle_collision_radius')
    )
    
    
    #internal variables
    bpy.utils.register_class(JiggleBone)
    PoseBone.jiggle = PointerProperty(type=JiggleBone, override={'LIBRARY_OVERRIDABLE'})
    bpy.utils.register_class(JiggleObject)
    Object.jiggle = PointerProperty(type=JiggleObject, override={'LIBRARY_OVERRIDABLE'})
    bpy.utils.register_class(JiggleScene)
    Scene.jiggle = PointerProperty(type=JiggleScene, override={'LIBRARY_OVERRIDABLE'})

    bpy.utils.register_class(SCENE_OT_JiggleReset)
    bpy.utils.register_class(ANIM_OT_JiggleClearKeyframes)
    bpy.utils.register_class(SCENE_OT_JiggleProfile)
    bpy.utils.register_class(ARMATURE_OT_JiggleCopy)
    bpy.utils.register_class(ARMATURE_OT_JiggleSelect)
    bpy.utils.register_class(ARMATURE_OT_JiggleBake)
    bpy.utils.register_class(JIGGLE_PT_Settings)
    bpy.utils.register_class(JIGGLE_PT_Bone)
    bpy.utils.register_class(JIGGLE_PT_NoKeyframesWarning)
    bpy.utils.register_class(JIGGLE_PT_ConnectedBonesWarning)
    bpy.utils.register_class(JIGGLE_PT_BoneConstraintsWarning)
    bpy.utils.register_class(JIGGLE_PT_MeshCollisionWarning)
    bpy.utils.register_class(JIGGLE_PT_FrameSkippingEnabledWarning)
    bpy.utils.register_class(JIGGLE_PT_Utilities)
    bpy.utils.register_class(JIGGLE_PT_Wind)
    bpy.utils.register_class(JIGGLE_PT_Bake)
    bpy.utils.register_class(JIGGLE_PT_Debug)
    bpy.utils.register_class(JIGGLE_OT_bone_connected_disable)
    bpy.utils.register_class(JIGGLE_OT_bone_constraints_disable)
    bpy.utils.register_class(VIEW3D_OT_JiggleTogglePoseOverlay)
    bpy.utils.register_class(VIEW3D_OT_JiggleToggleSimulationOverlay)
    bpy.utils.register_class(SCENE_OT_JiggleToggleProfiler)
    bpy.utils.register_class(JIGGLE_PT_JiggleBonePresets)
    bpy.utils.register_class(JIGGLE_MT_JiggleBonePresets)
    bpy.utils.register_class(JIGGLE_OT_AddJiggleBonePreset)


    bpy.app.handlers.frame_change_post.append(jiggle_post)
    bpy.app.handlers.render_pre.append(jiggle_render_pre)
    bpy.app.handlers.render_post.append(jiggle_render_post)
    bpy.app.handlers.render_cancel.append(jiggle_render_cancel)
    bpy.app.handlers.animation_playback_pre.append(jiggle_playback_start)
    bpy.app.handlers.animation_playback_post.append(jiggle_playback_end)
    bpy.app.handlers.load_post.append(jiggle_file_load_post)

    # Debugging for NLA Bake
    bpy.app.handlers.frame_change_pre.append(debug_frame_change_pre)
    bpy.app.handlers.frame_change_post.append(debug_frame_change_post)

def unregister():
    del bpy.types.WindowManager.jiggle_show_rest_pose
    del bpy.types.WindowManager.jiggle_show_simulation
    bpy.utils.unregister_class(JiggleBone)
    bpy.utils.unregister_class(JiggleObject)
    bpy.utils.unregister_class(JiggleScene)
    bpy.utils.unregister_class(SCENE_OT_JiggleReset)
    bpy.utils.unregister_class(ANIM_OT_JiggleClearKeyframes)
    bpy.utils.unregister_class(SCENE_OT_JiggleProfile)
    bpy.utils.unregister_class(ARMATURE_OT_JiggleCopy)
    bpy.utils.unregister_class(ARMATURE_OT_JiggleSelect)
    bpy.utils.unregister_class(ARMATURE_OT_JiggleBake)
    bpy.utils.unregister_class(JIGGLE_PT_Settings)
    bpy.utils.unregister_class(JIGGLE_PT_Bone)
    bpy.utils.unregister_class(JIGGLE_PT_NoKeyframesWarning)
    bpy.utils.unregister_class(JIGGLE_PT_ConnectedBonesWarning)
    bpy.utils.unregister_class(JIGGLE_PT_BoneConstraintsWarning)
    bpy.utils.unregister_class(JIGGLE_PT_MeshCollisionWarning)
    bpy.utils.unregister_class(JIGGLE_PT_FrameSkippingEnabledWarning)
    bpy.utils.unregister_class(JIGGLE_PT_Bake)
    bpy.utils.unregister_class(JIGGLE_PT_Wind)
    bpy.utils.unregister_class(JIGGLE_PT_Debug)
    bpy.utils.unregister_class(JIGGLE_PT_Utilities)
    bpy.utils.unregister_class(JIGGLE_OT_bone_connected_disable)
    bpy.utils.unregister_class(JIGGLE_OT_bone_constraints_disable)
    bpy.utils.unregister_class(VIEW3D_OT_JiggleTogglePoseOverlay)
    bpy.utils.unregister_class(VIEW3D_OT_JiggleToggleSimulationOverlay)
    bpy.utils.unregister_class(SCENE_OT_JiggleToggleProfiler)
    bpy.utils.unregister_class(JIGGLE_PT_JiggleBonePresets)
    bpy.utils.unregister_class(JIGGLE_MT_JiggleBonePresets)
    bpy.utils.unregister_class(JIGGLE_OT_AddJiggleBonePreset)

    bpy.app.handlers.frame_change_post.remove(jiggle_post)
    bpy.app.handlers.render_pre.remove(jiggle_render_pre)
    bpy.app.handlers.render_post.remove(jiggle_render_post)
    bpy.app.handlers.render_cancel.remove(jiggle_render_cancel)
    bpy.app.handlers.animation_playback_pre.remove(jiggle_playback_start)
    bpy.app.handlers.animation_playback_post.remove(jiggle_playback_end)
    bpy.app.handlers.load_post.remove(jiggle_file_load_post)

    # Debugging for NLA Bake
    bpy.app.handlers.frame_change_pre.remove(debug_frame_change_pre)
    bpy.app.handlers.frame_change_post.remove(debug_frame_change_post)

    global _jiggle_globals
    _jiggle_globals.on_unregister()

    bpy.utils.unregister_preset_path(os.path.dirname(__file__))
    
if __name__ == "__main__":
    register()
