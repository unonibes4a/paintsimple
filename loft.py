bl_info = {
    "name": "X-Loft Profiles & Rails",
    "author": "Custom Addon",
    "version": (2, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > X-Loft",
    "description": "Multi-profile and multi-rail Loft surface generator with mismatched vertex counts",
    "category": "Mesh",
}

import json
import math
from collections import deque
import bpy
import bmesh
from mathutils import Vector


# ==============================================================================
# Geometry & Math Helpers
# ==============================================================================

def find_edge_components(edges):
    """Splits a list of edges into connected components."""
    edge_set = set(edges)
    visited = set()
    components = []

    for start_edge in edges:
        if start_edge in visited:
            continue
        comp = []
        queue = deque([start_edge])
        visited.add(start_edge)

        while queue:
            edge = queue.popleft()
            comp.append(edge)
            for v in edge.verts:
                for adj_e in v.link_edges:
                    if adj_e in edge_set and adj_e not in visited:
                        visited.add(adj_e)
                        queue.append(adj_e)
        components.append(comp)

    return components


def order_chain(edges):
    """Orders vertices along a single open or closed edge chain."""
    adj = {}
    for e in edges:
        v0, v1 = e.verts
        adj.setdefault(v0, []).append(v1)
        adj.setdefault(v1, []).append(v0)

    for neighbors in adj.values():
        if len(neighbors) > 2:
            return None, False  # Branching detected

    endpoints = [v for v, neighbors in adj.items() if len(neighbors) == 1]

    if len(endpoints) == 2:
        is_closed = False
        start = endpoints[0]
    elif len(endpoints) == 0 and len(adj) >= 3:
        is_closed = True
        start = next(iter(adj.keys()))
    else:
        return None, False

    ordered = [start]
    prev = None
    curr = start

    while True:
        neighbors = adj[curr]
        next_v = None
        for n in neighbors:
            if n != prev:
                next_v = n
                break
        if next_v is None or (is_closed and next_v == start):
            break
        ordered.append(next_v)
        prev = curr
        curr = next_v

    return ordered, is_closed


def extract_single_chain_from_selection(context):
    """Extracts 1 ordered chain (world coords, is_closed, obj_name, vert_indices) from current selection."""
    if context.mode == 'EDIT_MESH':
        objs = [o for o in context.objects_in_mode if o.type == 'MESH']
        found = []
        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            sel_edges = [e for e in bm.edges if e.select]
            if not sel_edges:
                continue
            comps = find_edge_components(sel_edges)
            for comp in comps:
                verts, is_closed = order_chain(comp)
                if verts is None:
                    return None, "Selected edges cannot have branches."
                coords = [obj.matrix_world @ v.co for v in verts]
                indices = [v.index for v in verts]
                found.append((coords, is_closed, obj.name, indices))

        if len(found) != 1:
            return None, f"Select exactly 1 continuous edge chain (found {len(found)})."
        return found[0], None

    if context.mode == 'OBJECT':
        meshes = [o for o in context.selected_objects if o.type == 'MESH']
        if len(meshes) != 1:
            return None, "Select exactly 1 Mesh object in Object Mode."
        obj = meshes[0]
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        edges = [e for e in bm.edges if e.is_boundary] if len(bm.faces) > 0 else list(bm.edges)
        if not edges:
            bm.free()
            return None, "Selected Mesh has no valid edges."
        comps = find_edge_components(edges)
        if len(comps) != 1:
            bm.free()
            return None, f"Mesh must contain 1 continuous edge chain (found {len(comps)})."
        verts, is_closed = order_chain(comps[0])
        if verts is None:
            bm.free()
            return None, "Edge chain cannot have branches."
        coords = [obj.matrix_world @ v.co for v in verts]
        indices = [v.index for v in verts]
        bm.free()
        return (coords, is_closed, obj.name, indices), None

    return None, "Switch to Object Mode or Edit Mode."


def get_item_world_coords(item):
    """Returns live world coordinates if source object matches, else saved snapshot."""
    obj = bpy.data.objects.get(item.obj_name)
    if obj is not None and obj.type == 'MESH' and item.vert_indices_str:
        try:
            indices = [int(x) for x in item.vert_indices_str.split(",") if x]
            mesh_verts = obj.data.vertices
            if indices and max(indices) < len(mesh_verts):
                return [obj.matrix_world @ mesh_verts[idx].co for idx in indices]
        except Exception:
            pass

    raw = json.loads(item.coords_json)
    return [Vector(c) for c in raw]


def compute_arc_params_pts(pts, is_closed=False):
    """Computes normalized [0..1] arc-length parameters for a list of Vectors."""
    work = list(pts) + ([pts[0]] if is_closed else [])
    lengths = [0.0]
    total = 0.0
    for i in range(len(work) - 1):
        total += (work[i + 1] - work[i]).length
        lengths.append(total)

    if total < 1e-8:
        n = len(work)
        return [i / max(1, n - 1) for i in range(n)]
    return [l / total for l in lengths]


def sample_pts(pts, params, t, is_closed=False):
    """Samples a polyline at arc parameter t in [0..1]."""
    work = list(pts) + ([pts[0]] if is_closed else [])
    if t <= 0.0:
        return work[0].copy()
    if t >= 1.0:
        return work[-1].copy()

    for i in range(len(params) - 1):
        t0, t1 = params[i], params[i + 1]
        if t0 <= t <= t1:
            span = t1 - t0
            alpha = (t - t0) / span if span > 1e-8 else 0.0
            return work[i].lerp(work[i + 1], alpha)
    return work[-1].copy()


def slice_polyline(pts, params, t_start, t_end):
    """Extracts a sub-polyline between t_start and t_end."""
    if t_end < t_start:
        t_start, t_end = t_end, t_start
    result = [sample_pts(pts, params, t_start, False)]
    for p, t in zip(pts, params):
        if t_start + 1e-5 < t < t_end - 1e-5:
            result.append(p.copy())
    result.append(sample_pts(pts, params, t_end, False))
    return result


def closest_u_and_dist(pts, params, query_pt, is_closed=False):
    """Finds the closest parameter u in [0..1] and distance from query_pt to polyline."""
    work = list(pts) + ([pts[0]] if is_closed else [])
    best_dist_sq = float('inf')
    best_u = 0.0

    for i in range(len(work) - 1):
        a = work[i]
        b = work[i + 1]
        ab = b - a
        ab_len_sq = ab.length_squared
        if ab_len_sq < 1e-12:
            proj = a
            s = 0.0
        else:
            s = max(0.0, min(1.0, (query_pt - a).dot(ab) / ab_len_sq))
            proj = a + ab * s
        d_sq = (query_pt - proj).length_squared
        if d_sq < best_dist_sq:
            best_dist_sq = d_sq
            best_u = params[i] + s * (params[i + 1] - params[i])

    return best_u, math.sqrt(best_dist_sq)


def align_pts_to_reference(ref_pts, target_pts, is_closed=False):
    """Aligns target_pts direction (and start vertex if closed) to match ref_pts."""
    pts = list(target_pts)
    if is_closed:
        best_idx = min(range(len(pts)), key=lambda idx: (pts[idx] - ref_pts[0]).length_squared)
        pts = pts[best_idx:] + pts[:best_idx]
        if len(ref_pts) > 2 and len(pts) > 2:
            d_same = (ref_pts[1] - pts[1]).length_squared
            d_rev = (ref_pts[1] - pts[-1]).length_squared
            if d_rev < d_same:
                pts = [pts[0]] + list(reversed(pts[1:]))
    else:
        d_same = (ref_pts[0] - pts[0]).length + (ref_pts[-1] - pts[-1]).length
        d_rev = (ref_pts[0] - pts[-1]).length + (ref_pts[-1] - pts[0]).length
        if d_rev < d_same:
            pts.reverse()
    return pts


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def eval_multi_rail_offset(rail_entries, u, v, is_closed):
    """
    Computes the blended rail deviation offset at (u, v).
    rail_entries: list of dicts with keys {'pts', 'params', 'u_a', 'u_b'}
    """
    if not rail_entries:
        return Vector((0.0, 0.0, 0.0))

    samples = []
    for r in rail_entries:
        r_pts = r['pts']
        r_params = r['params']
        r_pos = sample_pts(r_pts, r_params, v, False)
        r_chord = r_pts[0].lerp(r_pts[-1], v)
        delta = r_pos - r_chord

        if is_closed:
            # Circular interpolation of u
            ua, ub = r['u_a'], r['u_b']
            diff = ub - ua
            if diff > 0.5:
                diff -= 1.0
            elif diff < -0.5:
                diff += 1.0
            uk = (ua + v * diff) % 1.0
        else:
            uk = (1.0 - v) * r['u_a'] + v * r['u_b']

        samples.append((uk, delta))

    samples.sort(key=lambda item: item[0])

    if is_closed:
        if len(samples) == 1:
            uk, dk = samples[0]
            ang = 2.0 * math.pi * (u - uk)
            weight = 0.5 * (1.0 + math.cos(ang))
            return dk * weight

        wrapped = [(samples[-1][0] - 1.0, samples[-1][1])] + samples + [(samples[0][0] + 1.0, samples[0][1])]
        for i in range(len(wrapped) - 1):
            u0, d0 = wrapped[i]
            u1, d1 = wrapped[i + 1]
            if u0 <= u <= u1:
                span = u1 - u0
                t = (u - u0) / span if span > 1e-8 else 0.0
                return d0.lerp(d1, t)
        return Vector((0.0, 0.0, 0.0))

    # Open chain
    anchors = []
    u_first, d_first = samples[0]
    if u_first > 0.05:
        anchors.append((0.0, Vector((0.0, 0.0, 0.0))))
    else:
        anchors.append((0.0, d_first))

    for uk, dk in samples:
        if not anchors or abs(uk - anchors[-1][0]) > 1e-5:
            anchors.append((uk, dk))
        else:
            anchors[-1] = (uk, (anchors[-1][1] + dk) * 0.5)

    u_last, d_last = samples[-1]
    if u_last < 0.95:
        anchors.append((1.0, Vector((0.0, 0.0, 0.0))))
    else:
        if abs(1.0 - anchors[-1][0]) > 1e-5:
            anchors.append((1.0, d_last))
        else:
            anchors[-1] = (1.0, d_last)

    use_smoothstep = not (len(samples) == 2 and u_first <= 0.05 and u_last >= 0.95)

    for i in range(len(anchors) - 1):
        u0, d0 = anchors[i]
        u1, d1 = anchors[i + 1]
        if u0 <= u <= u1:
            span = u1 - u0
            t = (u - u0) / span if span > 1e-8 else 0.0
            if use_smoothstep:
                t = smoothstep(t)
            return d0.lerp(d1, t)

    return Vector((0.0, 0.0, 0.0))


def stitch_rows(bm, row1, t1, row2, t2):
    """Stitches two rows with differing vertex counts preserving winding order."""
    faces = []
    l1 = len(row1)
    l2 = len(row2)
    i = 0
    j = 0

    while i < l1 - 1 or j < l2 - 1:
        if i == l1 - 1:
            verts_tri = (row1[i], row2[j], row2[j + 1])
            j += 1
        elif j == l2 - 1:
            verts_tri = (row1[i], row2[j], row1[i + 1])
            i += 1
        else:
            diff_i = abs(t1[i + 1] - t2[j])
            diff_j = abs(t1[i] - t2[j + 1])
            if abs(diff_i - diff_j) < 1e-4:
                diag_i = (row1[i + 1].co - row2[j].co).length
                diag_j = (row1[i].co - row2[j + 1].co).length
                advance_i = diag_i <= diag_j
            else:
                advance_i = diff_i <= diff_j

            if advance_i:
                verts_tri = (row1[i], row2[j], row1[i + 1])
                i += 1
            else:
                verts_tri = (row1[i], row2[j], row2[j + 1])
                j += 1

        if len(set(verts_tri)) == 3 and bm.faces.get(verts_tri) is None:
            try:
                faces.append(bm.faces.new(verts_tri))
            except ValueError:
                pass

    return faces


def renumber_items(collection, prefix):
    for idx, item in enumerate(collection):
        item.name = f"{prefix}{idx + 1}"


# ==============================================================================
# Property Groups & UILists
# ==============================================================================

class XLOFT_ProfileItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Name", default="P1")
    obj_name: bpy.props.StringProperty(name="Object", default="")
    vert_indices_str: bpy.props.StringProperty(name="Indices", default="")
    coords_json: bpy.props.StringProperty(name="Coords", default="[]")
    is_closed: bpy.props.BoolProperty(name="Closed", default=False)
    vert_count: bpy.props.IntProperty(name="Verts", default=0)


class XLOFT_RailItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Name", default="R1")
    obj_name: bpy.props.StringProperty(name="Object", default="")
    vert_indices_str: bpy.props.StringProperty(name="Indices", default="")
    coords_json: bpy.props.StringProperty(name="Coords", default="[]")
    is_closed: bpy.props.BoolProperty(name="Closed", default=False)
    vert_count: bpy.props.IntProperty(name="Verts", default=0)
    profile_a: bpy.props.IntProperty(
        name="Profile 1 (P#)",
        description="First profile number connected by this rail",
        default=1,
        min=1,
    )
    profile_b: bpy.props.IntProperty(
        name="Profile 2 (P#)",
        description="Second profile number connected by this rail",
        default=2,
        min=1,
    )


class XLOFT_UL_profiles(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.label(text=item.name, icon='CURVE_DATA' if item.is_closed else 'EDGESEL')
            row.label(text=f"{item.vert_count} verts")
            row.label(text="Closed" if item.is_closed else "Open")
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.name)


class XLOFT_UL_rails(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.label(text=item.name, icon='CURVE_PATH')
            row.label(text=f"P{item.profile_a} - P{item.profile_b}")
            row.label(text=f"{item.vert_count} v")
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.name)


# ==============================================================================
# Operators: Profiles
# ==============================================================================

class XLOFT_OT_add_profile(bpy.types.Operator):
    bl_idname = "xloft.add_profile"
    bl_label = "Add Profile"
    bl_description = "Store selected edge chain or mesh object as a new Profile (P#)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'}

    def execute(self, context):
        data, err = extract_single_chain_from_selection(context)
        if err:
            self.report({'WARNING'}, err)
            return {'CANCELLED'}

        coords, is_closed, obj_name, indices = data
        profiles = context.scene.xloft_profiles
        item = profiles.add()
        item.obj_name = obj_name
        item.vert_indices_str = ",".join(str(i) for i in indices)
        item.coords_json = json.dumps([[v.x, v.y, v.z] for v in coords])
        item.is_closed = is_closed
        item.vert_count = len(coords)

        renumber_items(profiles, "P")
        context.scene.xloft_profiles_index = len(profiles) - 1
        return {'FINISHED'}


class XLOFT_OT_delete_profile(bpy.types.Operator):
    bl_idname = "xloft.delete_profile"
    bl_label = "Delete Profile"
    bl_description = "Delete the selected Profile from the list"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_profiles) > 0

    def execute(self, context):
        scene = context.scene
        profiles = scene.xloft_profiles
        idx = scene.xloft_profiles_index
        if 0 <= idx < len(profiles):
            profiles.remove(idx)
            renumber_items(profiles, "P")
            scene.xloft_profiles_index = min(max(0, idx - 1), max(0, len(profiles) - 1))
        return {'FINISHED'}


class XLOFT_OT_move_profile(bpy.types.Operator):
    bl_idname = "xloft.move_profile"
    bl_label = "Move Profile"
    bl_description = "Reorder the selected Profile"
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.EnumProperty(items=[('UP', "Up", ""), ('DOWN', "Down", "")])

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_profiles) > 1

    def execute(self, context):
        scene = context.scene
        profiles = scene.xloft_profiles
        idx = scene.xloft_profiles_index
        new_idx = idx - 1 if self.direction == 'UP' else idx + 1
        if 0 <= new_idx < len(profiles):
            profiles.move(idx, new_idx)
            renumber_items(profiles, "P")
            scene.xloft_profiles_index = new_idx
        return {'FINISHED'}


class XLOFT_OT_clear_profiles(bpy.types.Operator):
    bl_idname = "xloft.clear_profiles"
    bl_label = "Clear Profiles"
    bl_description = "Remove all stored Profiles"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_profiles) > 0

    def execute(self, context):
        context.scene.xloft_profiles.clear()
        context.scene.xloft_profiles_index = 0
        return {'FINISHED'}


# ==============================================================================
# Operators: Rails
# ==============================================================================

class XLOFT_OT_add_rail(bpy.types.Operator):
    bl_idname = "xloft.add_rail"
    bl_label = "Add Rail"
    bl_description = "Store selected edge chain or mesh object as a new Rail (R#)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'}

    def execute(self, context):
        data, err = extract_single_chain_from_selection(context)
        if err:
            self.report({'WARNING'}, err)
            return {'CANCELLED'}

        coords, is_closed, obj_name, indices = data
        if is_closed:
            self.report({'WARNING'}, "A Rail should be an open curve between two Profiles.")
            return {'CANCELLED'}

        scene = context.scene
        rails = scene.xloft_rails
        item = rails.add()
        item.obj_name = obj_name
        item.vert_indices_str = ",".join(str(i) for i in indices)
        item.coords_json = json.dumps([[v.x, v.y, v.z] for v in coords])
        item.is_closed = False
        item.vert_count = len(coords)

        # Auto-detect closest start & end profiles
        profiles = scene.xloft_profiles
        if len(profiles) >= 2:
            p_data = []
            for p_item in profiles:
                p_pts = get_item_world_coords(p_item)
                p_params = compute_arc_params_pts(p_pts, p_item.is_closed)
                p_data.append((p_pts, p_params, p_item.is_closed))

            best_a = min(range(len(p_data)), key=lambda i: closest_u_and_dist(*p_data[i][:2], coords[0], p_data[i][2])[1])
            best_b = min(range(len(p_data)), key=lambda i: closest_u_and_dist(*p_data[i][:2], coords[-1], p_data[i][2])[1])
            if best_a != best_b:
                item.profile_a = min(best_a, best_b) + 1
                item.profile_b = max(best_a, best_b) + 1
            else:
                item.profile_a = max(1, len(profiles) - 1)
                item.profile_b = len(profiles)
        else:
            item.profile_a = 1
            item.profile_b = 2

        renumber_items(rails, "R")
        scene.xloft_rails_index = len(rails) - 1
        return {'FINISHED'}


class XLOFT_OT_delete_rail(bpy.types.Operator):
    bl_idname = "xloft.delete_rail"
    bl_label = "Delete Rail"
    bl_description = "Delete the selected Rail from the list"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_rails) > 0

    def execute(self, context):
        scene = context.scene
        rails = scene.xloft_rails
        idx = scene.xloft_rails_index
        if 0 <= idx < len(rails):
            rails.remove(idx)
            renumber_items(rails, "R")
            scene.xloft_rails_index = min(max(0, idx - 1), max(0, len(rails) - 1))
        return {'FINISHED'}


class XLOFT_OT_clear_rails(bpy.types.Operator):
    bl_idname = "xloft.clear_rails"
    bl_label = "Clear Rails"
    bl_description = "Remove all stored Rails"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_rails) > 0

    def execute(self, context):
        context.scene.xloft_rails.clear()
        context.scene.xloft_rails_index = 0
        return {'FINISHED'}


# ==============================================================================
# Operator: Generate Surface
# ==============================================================================

class XLOFT_OT_generate_surface(bpy.types.Operator):
    bl_idname = "xloft.generate_surface"
    bl_label = "Generate Surface"
    bl_description = "Generate lofted surface across stored Profiles using assigned Rails"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_profiles) >= 2

    def execute(self, context):
        scene = context.scene
        profiles = scene.xloft_profiles
        rails = scene.xloft_rails

        n_profiles = len(profiles)
        if n_profiles < 2:
            self.report({'WARNING'}, "Store at least 2 Profiles first.")
            return {'CANCELLED'}

        # 1. Load and validate profile coordinates
        closed_flags = [p.is_closed for p in profiles]
        if len(set(closed_flags)) > 1:
            self.report({'WARNING'}, "All Profiles must be either all Open or all Closed.")
            return {'CANCELLED'}
        is_closed = closed_flags[0]

        prof_pts_list = []
        for idx, p_item in enumerate(profiles):
            pts = get_item_world_coords(p_item)
            if len(pts) < 2:
                self.report({'WARNING'}, f"{p_item.name} has fewer than 2 vertices.")
                return {'CANCELLED'}
            if idx > 0:
                pts = align_pts_to_reference(prof_pts_list[idx - 1], pts, is_closed)
            prof_pts_list.append(pts)

        prof_params_list = [compute_arc_params_pts(pts, is_closed) for pts in prof_pts_list]

        # 2. Assign rails to consecutive profile segments (k, k+1)
        segment_rails = [[] for _ in range(n_profiles - 1)]

        for r_item in rails:
            pa = r_item.profile_a
            pb = r_item.profile_b
            if pa == pb or pa < 1 or pb < 1 or pa > n_profiles or pb > n_profiles:
                self.report({'WARNING'}, f"{r_item.name} has invalid profile targets (P{pa} - P{pb}). Skipped.")
                continue

            idx_a = min(pa, pb) - 1
            idx_b = max(pa, pb) - 1

            r_pts = get_item_world_coords(r_item)
            if len(r_pts) < 2:
                continue

            # Orient rail from idx_a -> idx_b
            d_same = (
                closest_u_and_dist(prof_pts_list[idx_a], prof_params_list[idx_a], r_pts[0], is_closed)[1]
                + closest_u_and_dist(prof_pts_list[idx_b], prof_params_list[idx_b], r_pts[-1], is_closed)[1]
            )
            d_rev = (
                closest_u_and_dist(prof_pts_list[idx_a], prof_params_list[idx_a], r_pts[-1], is_closed)[1]
                + closest_u_and_dist(prof_pts_list[idx_b], prof_params_list[idx_b], r_pts[0], is_closed)[1]
            )
            if d_rev < d_same:
                r_pts = list(reversed(r_pts))

            r_params = compute_arc_params_pts(r_pts, False)

            if idx_b - idx_a == 1:
                u_a, _ = closest_u_and_dist(prof_pts_list[idx_a], prof_params_list[idx_a], r_pts[0], is_closed)
                u_b, _ = closest_u_and_dist(prof_pts_list[idx_b], prof_params_list[idx_b], r_pts[-1], is_closed)
                segment_rails[idx_a].append({
                    'pts': r_pts,
                    'params': r_params,
                    'u_a': u_a,
                    'u_b': u_b,
                })
            else:
                # Split spanning rail at intermediate profiles
                split_t = [0.0]
                for mid_idx in range(idx_a + 1, idx_b):
                    best_t = 0.5
                    best_d = float('inf')
                    steps = max(20, len(r_pts) * 2)
                    for s in range(1, steps):
                        t_cand = s / steps
                        pt_cand = sample_pts(r_pts, r_params, t_cand, False)
                        _, d_cand = closest_u_and_dist(prof_pts_list[mid_idx], prof_params_list[mid_idx], pt_cand, is_closed)
                        if d_cand < best_d:
                            best_d = d_cand
                            best_t = t_cand
                    split_t.append(max(split_t[-1] + 1e-4, min(0.999, best_t)))
                split_t.append(1.0)

                for seg_offset in range(idx_b - idx_a):
                    seg_idx = idx_a + seg_offset
                    sub_pts = slice_polyline(r_pts, r_params, split_t[seg_offset], split_t[seg_offset + 1])
                    sub_params = compute_arc_params_pts(sub_pts, False)
                    u_a, _ = closest_u_and_dist(prof_pts_list[seg_idx], prof_params_list[seg_idx], sub_pts[0], is_closed)
                    u_b, _ = closest_u_and_dist(prof_pts_list[seg_idx + 1], prof_params_list[seg_idx + 1], sub_pts[-1], is_closed)
                    segment_rails[seg_idx].append({
                        'pts': sub_pts,
                        'params': sub_params,
                        'u_a': u_a,
                        'u_b': u_b,
                    })

        # 3. Build unified BMesh
        bm = bmesh.new()
        profile_bmverts = []
        for pts in prof_pts_list:
            profile_bmverts.append([bm.verts.new(co) for co in pts])

        cuts_v = scene.xloft_cuts_v
        smooth_iters = scene.xloft_smooth
        tri_to_quad = scene.xloft_tri_to_quad

        created_faces = []
        free_interior_verts = []

        for seg_idx in range(n_profiles - 1):
            pts_a = prof_pts_list[seg_idx]
            pts_b = prof_pts_list[seg_idx + 1]
            t_a = prof_params_list[seg_idx]
            t_b = prof_params_list[seg_idx + 1]
            verts_a = profile_bmverts[seg_idx]
            verts_b = profile_bmverts[seg_idx + 1]
            rails_here = segment_rails[seg_idx]

            cols = max(len(pts_a), len(pts_b))
            if is_closed:
                cols = max(cols, 4)
                u_vals = [j / cols for j in range(cols)]
            else:
                cols = max(cols, 2)
                u_vals = [j / (cols - 1) for j in range(cols)]

            grid_rows = []
            for r in range(1, cuts_v):
                v_param = r / cuts_v
                row = []

                # Identify rail u positions at this v to pin them during smoothing
                rail_u_at_v = []
                for rr in rails_here:
                    if is_closed:
                        diff = rr['u_b'] - rr['u_a']
                        if diff > 0.5:
                            diff -= 1.0
                        elif diff < -0.5:
                            diff += 1.0
                        rail_u_at_v.append((rr['u_a'] + v_param * diff) % 1.0)
                    else:
                        rail_u_at_v.append((1.0 - v_param) * rr['u_a'] + v_param * rr['u_b'])

                col_tol = 0.6 / max(1, cols - 1)

                for u in u_vals:
                    pa = sample_pts(pts_a, t_a, u, is_closed)
                    pb = sample_pts(pts_b, t_b, u, is_closed)
                    base_pos = pa.lerp(pb, v_param)
                    offset = eval_multi_rail_offset(rails_here, u, v_param, is_closed)
                    nv = bm.verts.new(base_pos + offset)
                    row.append(nv)

                    is_pinned_by_rail = False
                    for ru in rail_u_at_v:
                        dist_u = min(abs(u - ru), 1.0 - abs(u - ru)) if is_closed else abs(u - ru)
                        if dist_u <= col_tol:
                            is_pinned_by_rail = True
                            break
                    if not is_pinned_by_rail:
                        free_interior_verts.append(nv)

                grid_rows.append(row)

            row_a_wrapped = verts_a + ([verts_a[0]] if is_closed else [])
            row_b_wrapped = verts_b + ([verts_b[0]] if is_closed else [])
            t_grid = u_vals + ([1.0] if is_closed else [])

            if not grid_rows:
                created_faces.extend(stitch_rows(bm, row_a_wrapped, t_a, row_b_wrapped, t_b))
            else:
                first_row = grid_rows[0] + ([grid_rows[0][0]] if is_closed else [])
                created_faces.extend(stitch_rows(bm, row_a_wrapped, t_a, first_row, t_grid))

                for r in range(len(grid_rows) - 1):
                    r1 = grid_rows[r]
                    r2 = grid_rows[r + 1]
                    limit = cols if is_closed else cols - 1
                    for c in range(limit):
                        c_next = (c + 1) % cols
                        quad = (r1[c], r2[c], r2[c_next], r1[c_next])
                        try:
                            created_faces.append(bm.faces.new(quad))
                        except ValueError:
                            pass

                last_row = grid_rows[-1] + ([grid_rows[-1][0]] if is_closed else [])
                created_faces.extend(stitch_rows(bm, last_row, t_grid, row_b_wrapped, t_b))

        # 4. Laplacian smooth only on non-pinned interior vertices
        if smooth_iters > 0 and free_interior_verts:
            bm.verts.ensure_lookup_table()
            for _ in range(smooth_iters):
                new_positions = {}
                for v in free_interior_verts:
                    neighbors = [e.other_vert(v).co for e in v.link_edges]
                    if neighbors:
                        avg = sum(neighbors, Vector((0.0, 0.0, 0.0))) / len(neighbors)
                        new_positions[v] = v.co.lerp(avg, 0.5)
                for v, pos in new_positions.items():
                    v.co = pos

        created_faces = [f for f in created_faces if f.is_valid]
        if created_faces:
            bmesh.ops.recalc_face_normals(bm, faces=created_faces)

        if tri_to_quad and created_faces:
            bmesh.ops.join_triangles(
                bm,
                faces=created_faces,
                angle_face_threshold=math.radians(45),
                angle_shape_threshold=math.radians(45),
            )

        new_mesh = bpy.data.meshes.new("Loft_Surface")
        bm.to_mesh(new_mesh)
        bm.free()

        new_obj = bpy.data.objects.new("Loft_Surface", new_mesh)
        context.collection.objects.link(new_obj)

        if context.mode == 'OBJECT':
            bpy.ops.object.select_all(action='DESELECT')
            new_obj.select_set(True)
            context.view_layer.objects.active = new_obj

        return {'FINISHED'}


# ==============================================================================
# UI Panel
# ==============================================================================

class XLOFT_PT_main_panel(bpy.types.Panel):
    bl_label = "X-Loft Surface"
    bl_idname = "XLOFT_PT_main_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "X-Loft"

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        # --- Profiles Section ---
        box_p = layout.box()
        box_p.label(text="Profiles (P1, P2, ...)", icon='OUTLINER_OB_CURVE')

        row = box_p.row()
        row.template_list(
            "XLOFT_UL_profiles", "",
            scene, "xloft_profiles",
            scene, "xloft_profiles_index",
            rows=3,
        )

        col_btns = row.column(align=True)
        col_btns.operator("xloft.add_profile", text="", icon='ADD')
        col_btns.operator("xloft.delete_profile", text="", icon='REMOVE')
        col_btns.separator()
        op_up = col_btns.operator("xloft.move_profile", text="", icon='TRIA_UP')
        op_up.direction = 'UP'
        op_dn = col_btns.operator("xloft.move_profile", text="", icon='TRIA_DOWN')
        op_dn.direction = 'DOWN'
        col_btns.separator()
        col_btns.operator("xloft.clear_profiles", text="", icon='TRASH')

        row_actions_p = box_p.row(align=True)
        row_actions_p.operator("xloft.add_profile", text="Add Profile", icon='ADD')
        row_actions_p.operator("xloft.delete_profile", text="Delete Profile", icon='REMOVE')

        # --- Rails Section ---
        box_r = layout.box()
        box_r.label(text="Rails (R1, R2, ...)", icon='CURVE_PATH')

        row_r = box_r.row()
        row_r.template_list(
            "XLOFT_UL_rails", "",
            scene, "xloft_rails",
            scene, "xloft_rails_index",
            rows=3,
        )

        col_r_btns = row_r.column(align=True)
        col_r_btns.operator("xloft.add_rail", text="", icon='ADD')
        col_r_btns.operator("xloft.delete_rail", text="", icon='REMOVE')
        col_r_btns.separator()
        col_r_btns.operator("xloft.clear_rails", text="", icon='TRASH')

        row_actions_r = box_r.row(align=True)
        row_actions_r.operator("xloft.add_rail", text="Add Rail", icon='ADD')
        row_actions_r.operator("xloft.delete_rail", text="Delete Rail", icon='REMOVE')

        # Active Rail Controls (Profile 1 / Profile 2 inputs)
        if 0 <= scene.xloft_rails_index < len(scene.xloft_rails):
            active_rail = scene.xloft_rails[scene.xloft_rails_index]
            sub = box_r.box()
            sub.label(text=f"Rail Settings: {active_rail.name}", icon='PREFERENCES')
            row_inputs = sub.row(align=True)
            row_inputs.prop(active_rail, "profile_a", text="P1")
            row_inputs.prop(active_rail, "profile_b", text="P2")

            n_prof = len(scene.xloft_profiles)
            pa, pb = active_rail.profile_a, active_rail.profile_b
            if pa == pb or pa > n_prof or pb > n_prof:
                sub.label(text="Invalid profile range!", icon='ERROR')
            else:
                sub.label(text=f"Connects: P{pa} <-> P{pb}", icon='LINKED')

        # --- Surface Settings & Generate ---
        box_s = layout.box()
        box_s.label(text="Surface Settings", icon='MOD_SUBSURF')
        box_s.prop(scene, "xloft_cuts_v")
        box_s.prop(scene, "xloft_smooth")
        box_s.prop(scene, "xloft_tri_to_quad")

        layout.separator()
        col_gen = layout.column()
        col_gen.scale_y = 1.4
        col_gen.operator("xloft.generate_surface", text="Generate Surface", icon='SURFACE_DATA')


# ==============================================================================
# Registration
# ==============================================================================

classes = (
    XLOFT_ProfileItem,
    XLOFT_RailItem,
    XLOFT_UL_profiles,
    XLOFT_UL_rails,
    XLOFT_OT_add_profile,
    XLOFT_OT_delete_profile,
    XLOFT_OT_move_profile,
    XLOFT_OT_clear_profiles,
    XLOFT_OT_add_rail,
    XLOFT_OT_delete_rail,
    XLOFT_OT_clear_rails,
    XLOFT_OT_generate_surface,
    XLOFT_PT_main_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.xloft_profiles = bpy.props.CollectionProperty(type=XLOFT_ProfileItem)
    bpy.types.Scene.xloft_profiles_index = bpy.props.IntProperty(default=0)

    bpy.types.Scene.xloft_rails = bpy.props.CollectionProperty(type=XLOFT_RailItem)
    bpy.types.Scene.xloft_rails_index = bpy.props.IntProperty(default=0)

    bpy.types.Scene.xloft_cuts_v = bpy.props.IntProperty(
        name="V Segments",
        description="Number of subdivisions between each pair of Profiles",
        default=8,
        min=1,
        max=64,
    )
    bpy.types.Scene.xloft_smooth = bpy.props.IntProperty(
        name="Interior Smooth",
        description="Laplacian smoothing iterations on interior vertices",
        default=4,
        min=0,
        max=50,
    )
    bpy.types.Scene.xloft_tri_to_quad = bpy.props.BoolProperty(
        name="Tris to Quads",
        description="Convert adjacent triangles near profile seams to quads",
        default=True,
    )


def unregister():
    del bpy.types.Scene.xloft_profiles
    del bpy.types.Scene.xloft_profiles_index
    del bpy.types.Scene.xloft_rails
    del bpy.types.Scene.xloft_rails_index
    del bpy.types.Scene.xloft_cuts_v
    del bpy.types.Scene.xloft_smooth
    del bpy.types.Scene.xloft_tri_to_quad

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()