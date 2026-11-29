bl_info = {
    "name": "X-Loft Profiles & Rails",
    "author": "Custom Addon",
    "version": (2, 2, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > X-Loft",
    "description": "Multi-profile and multi-rail Loft surface generator (Mesh & Curve, open/closed/mixed)",
    "category": "Mesh",
}

import json
import math
from collections import deque
import bpy
import bmesh
from mathutils import Vector
from mathutils.geometry import interpolate_bezier


# ==============================================================================
# Geometry & Curve Extraction Helpers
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
            return None, False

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


def extract_chains_from_mesh_bm(bm, obj, edges):
    """Extracts ordered chains from a Mesh BMesh."""
    comps = find_edge_components(edges)
    chains = []
    active_elem = bm.select_history.active if hasattr(bm, "select_history") else None

    for comp in comps:
        verts, is_closed = order_chain(comp)
        if verts is None:
            return None, "Edge chain cannot have branches."

        is_active_comp = False
        if active_elem is not None:
            if isinstance(active_elem, bmesh.types.BMVert) and active_elem in verts:
                is_active_comp = True
            elif isinstance(active_elem, bmesh.types.BMEdge) and active_elem in comp:
                is_active_comp = True

        coords = [obj.matrix_world @ v.co for v in verts]
        indices = [v.index for v in verts]
        chains.append({
            'coords': coords,
            'is_closed': is_closed,
            'obj_name': obj.name,
            'obj_type': 'MESH',
            'indices': indices,
            'spline_index': 0,
            'is_active': is_active_comp,
        })

    if len(chains) == 2:
        if chains[0]['is_active'] and not chains[1]['is_active']:
            chains = [chains[1], chains[0]]

    return chains, None


def extract_chains_from_curve_obj(context, obj, selected_only=False):
    """Extracts ordered world-space chains from a CURVE object."""
    data = obj.data
    selected_spline_indices = None

    if selected_only:
        selected_spline_indices = set()
        for s_idx, sp in enumerate(data.splines):
            if sp.type == 'BEZIER':
                if any(
                    bp.select_control_point or bp.select_left_handle or bp.select_right_handle
                    for bp in sp.bezier_points
                ):
                    selected_spline_indices.add(s_idx)
            else:
                if any(pt.select for pt in sp.points):
                    selected_spline_indices.add(s_idx)
        if not selected_spline_indices:
            return None, "No selected spline points in Curve."

    if data.bevel_depth == 0.0 and data.extrude == 0.0 and selected_spline_indices is None:
        depsgraph = context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        temp_mesh = eval_obj.to_mesh()
        if temp_mesh is not None:
            bm = bmesh.new()
            bm.from_mesh(temp_mesh)
            eval_obj.to_mesh_clear()

            edges = [e for e in bm.edges if e.is_boundary] if len(bm.faces) > 0 else list(bm.edges)
            if edges:
                comps = find_edge_components(edges)
                chains = []
                for s_idx, comp in enumerate(comps):
                    verts, is_closed = order_chain(comp)
                    if verts is None:
                        bm.free()
                        return None, "Curve chain cannot have branches."
                    coords = [obj.matrix_world @ v.co for v in verts]
                    chains.append({
                        'coords': coords,
                        'is_closed': is_closed,
                        'obj_name': obj.name,
                        'obj_type': 'CURVE',
                        'indices': [],
                        'spline_index': s_idx,
                        'is_active': False,
                    })
                bm.free()
                return chains, None
            bm.free()

    chains = []
    for s_idx, sp in enumerate(data.splines):
        if selected_spline_indices is not None and s_idx not in selected_spline_indices:
            continue
        is_closed = sp.use_cyclic_u
        if sp.type == 'BEZIER':
            bps = sp.bezier_points
            n_bp = len(bps)
            if n_bp < 2:
                continue
            res = max(1, sp.resolution_u)
            pts_local = []
            seg_count = n_bp if is_closed else n_bp - 1
            for i in range(seg_count):
                bp0 = bps[i]
                bp1 = bps[(i + 1) % n_bp]
                seg_pts = interpolate_bezier(bp0.co, bp0.handle_right, bp1.handle_left, bp1.co, res + 1)
                if i < seg_count - 1 or is_closed:
                    pts_local.extend(seg_pts[:-1])
                else:
                    pts_local.extend(seg_pts)
            coords = [obj.matrix_world @ p for p in pts_local]
        else:
            if len(sp.points) < 2:
                continue
            coords = [obj.matrix_world @ p.co.xyz for p in sp.points]

        chains.append({
            'coords': coords,
            'is_closed': is_closed,
            'obj_name': obj.name,
            'obj_type': 'CURVE',
            'indices': [],
            'spline_index': s_idx,
            'is_active': False,
        })

    if not chains:
        return None, "No valid splines found in Curve."
    return chains, None


def extract_chains_from_selection(context):
    """
    Extracts 1 or 2 ordered chains from current selection.
    When 2 objects are selected: non-active object is 1st, active object is 2nd.
    """
    if context.mode == 'EDIT_MESH':
        active = context.active_object
        objs = [o for o in context.objects_in_mode if o.type == 'MESH']

        if len(objs) == 2 and active in objs:
            other = [o for o in objs if o != active][0]
            ordered_objs = [other, active]
        else:
            ordered_objs = objs

        all_chains = []
        for obj in ordered_objs:
            bm = bmesh.from_edit_mesh(obj.data)
            sel_edges = [e for e in bm.edges if e.select]
            if not sel_edges:
                continue
            chains, err = extract_chains_from_mesh_bm(bm, obj, sel_edges)
            if err:
                return None, err
            all_chains.extend(chains)

        if not all_chains:
            return None, "Select 1 or 2 continuous edge chains in Edit Mode."
        if len(all_chains) > 2:
            return None, f"Select at most 2 chains at once (found {len(all_chains)})."
        return all_chains, None

    if context.mode == 'EDIT_CURVE':
        active = context.active_object
        objs = [o for o in context.objects_in_mode if o.type == 'CURVE']

        if len(objs) == 2 and active in objs:
            other = [o for o in objs if o != active][0]
            ordered_objs = [other, active]
        else:
            ordered_objs = objs

        all_chains = []
        for obj in ordered_objs:
            chains, err = extract_chains_from_curve_obj(context, obj, selected_only=True)
            if err:
                continue
            all_chains.extend(chains)

        if not all_chains:
            return None, "Select 1 or 2 splines in Edit Mode."
        if len(all_chains) > 2:
            return None, f"Select at most 2 splines at once (found {len(all_chains)})."
        return all_chains, None

    if context.mode == 'OBJECT':
        active = context.active_object
        valid_objs = [o for o in context.selected_objects if o.type in {'MESH', 'CURVE'}]

        if not valid_objs:
            return None, "Select 1 or 2 Mesh/Curve objects."
        if len(valid_objs) > 2:
            return None, "Select 1 or 2 Mesh/Curve objects at a time (non-active = 1st, active = 2nd)."

        if len(valid_objs) == 2 and active in valid_objs:
            other = [o for o in valid_objs if o != active][0]
            ordered_objs = [other, active]
        else:
            ordered_objs = valid_objs

        all_chains = []
        for obj in ordered_objs:
            if obj.type == 'MESH':
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                edges = [e for e in bm.edges if e.is_boundary] if len(bm.faces) > 0 else list(bm.edges)
                if not edges:
                    bm.free()
                    return None, f"Mesh '{obj.name}' has no valid edges."
                chains, err = extract_chains_from_mesh_bm(bm, obj, edges)
                bm.free()
                if err:
                    return None, err
                all_chains.extend(chains)
            elif obj.type == 'CURVE':
                chains, err = extract_chains_from_curve_obj(context, obj, selected_only=False)
                if err:
                    return None, err
                all_chains.extend(chains)

        if not all_chains:
            return None, "No valid edge chains or curves found."
        if len(all_chains) > 2:
            return None, f"Too many separate chains found ({len(all_chains)}). Max 2 at once."
        return all_chains, None

    return None, "Switch to Object Mode or Edit Mode."


def get_item_world_coords(context, item):
    """Returns live world coordinates if source object still matches, else saved snapshot."""
    obj = bpy.data.objects.get(item.obj_name)
    if obj is not None:
        if obj.type == 'MESH' and item.obj_type == 'MESH' and item.vert_indices_str:
            try:
                indices = [int(x) for x in item.vert_indices_str.split(",") if x]
                mesh_verts = obj.data.vertices
                if indices and max(indices) < len(mesh_verts):
                    return [obj.matrix_world @ mesh_verts[idx].co for idx in indices]
            except Exception:
                pass
        elif obj.type == 'CURVE' and item.obj_type == 'CURVE':
            chains, err = extract_chains_from_curve_obj(context, obj, selected_only=False)
            if not err and chains and 0 <= item.spline_index < len(chains):
                return chains[item.spline_index]['coords']

    raw = json.loads(item.coords_json)
    return [Vector(c) for c in raw]


# ==============================================================================
# Math Helpers
# ==============================================================================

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


def rotate_closed_pair(pts, verts, idx):
    return pts[idx:] + pts[:idx], verts[idx:] + verts[:idx]


def reverse_closed_pair(pts, verts):
    return [pts[0]] + list(reversed(pts[1:])), [verts[0]] + list(reversed(verts[1:]))


def should_reverse_by_quarters(pts_a, closed_a, pts_b, closed_b):
    """Compares orientation at u=0.25 and u=0.75 to avoid twisting for any open/closed combination."""
    ta = compute_arc_params_pts(pts_a, closed_a)
    tb = compute_arc_params_pts(pts_b, closed_b)
    pa_25 = sample_pts(pts_a, ta, 0.25, closed_a)
    pa_75 = sample_pts(pts_a, ta, 0.75, closed_a)
    pb_25 = sample_pts(pts_b, tb, 0.25, closed_b)
    pb_75 = sample_pts(pts_b, tb, 0.75, closed_b)
    d_same = (pa_25 - pb_25).length + (pa_75 - pb_75).length
    d_rev = (pa_25 - pb_75).length + (pa_75 - pb_25).length
    return d_rev < d_same


def align_pair_for_segment(pts_a, verts_a, closed_a, pts_b, verts_b, closed_b):
    """Aligns a pair of chains (Open/Open, Closed/Closed, or Mixed) without modifying shared BMVerts."""
    pa, va = list(pts_a), list(verts_a)
    pb, vb = list(pts_b), list(verts_b)

    if closed_a and closed_b:
        best_idx = min(range(len(pb)), key=lambda idx: (pb[idx] - pa[0]).length_squared)
        pb, vb = rotate_closed_pair(pb, vb, best_idx)
        if should_reverse_by_quarters(pa, True, pb, True):
            pb, vb = reverse_closed_pair(pb, vb)
    elif closed_a and not closed_b:
        gap_mid = (pb[0] + pb[-1]) * 0.5
        best_idx = min(range(len(pa)), key=lambda idx: (pa[idx] - gap_mid).length_squared)
        pa, va = rotate_closed_pair(pa, va, best_idx)
        if should_reverse_by_quarters(pa, True, pb, False):
            pa, va = reverse_closed_pair(pa, va)
    elif not closed_a and closed_b:
        gap_mid = (pa[0] + pa[-1]) * 0.5
        best_idx = min(range(len(pb)), key=lambda idx: (pb[idx] - gap_mid).length_squared)
        pb, vb = rotate_closed_pair(pb, vb, best_idx)
        if should_reverse_by_quarters(pa, False, pb, True):
            pb, vb = reverse_closed_pair(pb, vb)
    else:
        d_same = (pa[0] - pb[0]).length + (pa[-1] - pb[-1]).length
        d_rev = (pa[0] - pb[-1]).length + (pa[-1] - pb[0]).length
        if d_rev < d_same:
            pb.reverse()
            vb.reverse()

    return pa, va, pb, vb


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def eval_multi_rail_offset(rail_entries, u, v, is_closed_seg):
    """Computes the blended rail deviation offset at (u, v)."""
    if not rail_entries:
        return Vector((0.0, 0.0, 0.0))

    samples = []
    for r in rail_entries:
        r_pts = r['pts']
        r_params = r['params']
        r_pos = sample_pts(r_pts, r_params, v, False)
        r_chord = r_pts[0].lerp(r_pts[-1], v)
        delta = r_pos - r_chord

        if is_closed_seg:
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

    if is_closed_seg:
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
    obj_type: bpy.props.StringProperty(name="Type", default="MESH")
    spline_index: bpy.props.IntProperty(name="Spline Index", default=0)
    vert_indices_str: bpy.props.StringProperty(name="Indices", default="")
    coords_json: bpy.props.StringProperty(name="Coords", default="[]")
    is_closed: bpy.props.BoolProperty(name="Closed", default=False)
    vert_count: bpy.props.IntProperty(name="Verts", default=0)


class XLOFT_RailItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Name", default="R1")
    obj_name: bpy.props.StringProperty(name="Object", default="")
    obj_type: bpy.props.StringProperty(name="Type", default="MESH")
    spline_index: bpy.props.IntProperty(name="Spline Index", default=0)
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
            ico = 'OUTLINER_OB_CURVE' if item.obj_type == 'CURVE' else 'EDGESEL'
            row.label(text=item.name, icon=ico)
            row.label(text=f"{item.vert_count} verts")
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.name)


class XLOFT_UL_rails(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            ico = 'OUTLINER_OB_CURVE' if item.obj_type == 'CURVE' else 'CURVE_PATH'
            row.label(text=item.name, icon=ico)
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
    bl_description = "Store 1 or 2 selected Mesh/Curve chains as Profiles (non-active = 1st, active = 2nd)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        chains, err = extract_chains_from_selection(context)
        if err:
            self.report({'WARNING'}, err)
            return {'CANCELLED'}

        profiles = context.scene.xloft_profiles
        for ch in chains:
            item = profiles.add()
            item.obj_name = ch['obj_name']
            item.obj_type = ch['obj_type']
            item.spline_index = ch['spline_index']
            item.vert_indices_str = ",".join(str(i) for i in ch['indices'])
            item.coords_json = json.dumps([[v.x, v.y, v.z] for v in ch['coords']])
            item.is_closed = ch['is_closed']
            item.vert_count = len(ch['coords'])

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
    bl_description = "Store 1 or 2 selected Mesh/Curve chains as Rails (non-active = 1st, active = 2nd)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        chains, err = extract_chains_from_selection(context)
        if err:
            self.report({'WARNING'}, err)
            return {'CANCELLED'}

        for ch in chains:
            if ch['is_closed']:
                self.report({'WARNING'}, "A Rail must be an open curve between two Profiles.")
                return {'CANCELLED'}

        scene = context.scene
        rails = scene.xloft_rails
        profiles = scene.xloft_profiles

        p_data = []
        if len(profiles) >= 2:
            for p_item in profiles:
                p_pts = get_item_world_coords(context, p_item)
                p_params = compute_arc_params_pts(p_pts, p_item.is_closed)
                p_data.append((p_pts, p_params, p_item.is_closed))

        for ch in chains:
            coords = ch['coords']
            item = rails.add()
            item.obj_name = ch['obj_name']
            item.obj_type = ch['obj_type']
            item.spline_index = ch['spline_index']
            item.vert_indices_str = ",".join(str(i) for i in ch['indices'])
            item.coords_json = json.dumps([[v.x, v.y, v.z] for v in coords])
            item.is_closed = False
            item.vert_count = len(coords)

            if len(p_data) >= 2:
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

        # 1. Load profile coordinates & create shared BMVerts
        raw_pts_list = []
        closed_flags = []
        for p_item in profiles:
            pts = get_item_world_coords(context, p_item)
            if len(pts) < 2:
                self.report({'WARNING'}, f"{p_item.name} has fewer than 2 vertices.")
                return {'CANCELLED'}
            raw_pts_list.append(pts)
            closed_flags.append(p_item.is_closed)

        bm = bmesh.new()
        profile_bmverts = [[bm.verts.new(co) for co in pts] for pts in raw_pts_list]

        # 2. Align each consecutive segment (supports Open, Closed, or Mixed)
        seg_data = []
        for seg_idx in range(n_profiles - 1):
            if seg_idx == 0:
                base_pts_a = raw_pts_list[0]
                base_verts_a = profile_bmverts[0]
            else:
                # Keep continuity with previous segment's aligned end profile
                base_pts_a = seg_data[-1]['pts_b']
                base_verts_a = seg_data[-1]['verts_b']

            ca = closed_flags[seg_idx]
            cb = closed_flags[seg_idx + 1]
            pa, va, pb, vb = align_pair_for_segment(
                base_pts_a, base_verts_a, ca,
                raw_pts_list[seg_idx + 1], profile_bmverts[seg_idx + 1], cb,
            )
            seg_data.append({
                'pts_a': pa,
                'verts_a': va,
                'closed_a': ca,
                't_a': compute_arc_params_pts(pa, ca),
                'pts_b': pb,
                'verts_b': vb,
                'closed_b': cb,
                't_b': compute_arc_params_pts(pb, cb),
                'is_closed_seg': ca and cb,
            })

        # 3. Assign rails to segments
        segment_rails = [[] for _ in range(n_profiles - 1)]

        for r_item in rails:
            pa = r_item.profile_a
            pb = r_item.profile_b
            if pa == pb or pa < 1 or pb < 1 or pa > n_profiles or pb > n_profiles:
                self.report({'WARNING'}, f"{r_item.name} has invalid profile targets (P{pa} - P{pb}). Skipped.")
                continue

            idx_a = min(pa, pb) - 1
            idx_b = max(pa, pb) - 1

            r_pts = get_item_world_coords(context, r_item)
            if len(r_pts) < 2:
                continue

            start_seg = seg_data[idx_a]
            end_seg = seg_data[idx_b - 1]

            d_same = (
                closest_u_and_dist(start_seg['pts_a'], start_seg['t_a'], r_pts[0], start_seg['closed_a'])[1]
                + closest_u_and_dist(end_seg['pts_b'], end_seg['t_b'], r_pts[-1], end_seg['closed_b'])[1]
            )
            d_rev = (
                closest_u_and_dist(start_seg['pts_a'], start_seg['t_a'], r_pts[-1], start_seg['closed_a'])[1]
                + closest_u_and_dist(end_seg['pts_b'], end_seg['t_b'], r_pts[0], end_seg['closed_b'])[1]
            )
            if d_rev < d_same:
                r_pts = list(reversed(r_pts))

            r_params = compute_arc_params_pts(r_pts, False)

            if idx_b - idx_a == 1:
                u_a, _ = closest_u_and_dist(start_seg['pts_a'], start_seg['t_a'], r_pts[0], start_seg['closed_a'])
                u_b, _ = closest_u_and_dist(start_seg['pts_b'], start_seg['t_b'], r_pts[-1], start_seg['closed_b'])
                segment_rails[idx_a].append({
                    'pts': r_pts,
                    'params': r_params,
                    'u_a': u_a,
                    'u_b': u_b,
                })
            else:
                split_t = [0.0]
                for mid_idx in range(idx_a + 1, idx_b):
                    mid_seg = seg_data[mid_idx]
                    best_t = 0.5
                    best_d = float('inf')
                    steps = max(20, len(r_pts) * 2)
                    for s in range(1, steps):
                        t_cand = s / steps
                        pt_cand = sample_pts(r_pts, r_params, t_cand, False)
                        _, d_cand = closest_u_and_dist(mid_seg['pts_a'], mid_seg['t_a'], pt_cand, mid_seg['closed_a'])
                        if d_cand < best_d:
                            best_d = d_cand
                            best_t = t_cand
                    split_t.append(max(split_t[-1] + 1e-4, min(0.999, best_t)))
                split_t.append(1.0)

                for seg_offset in range(idx_b - idx_a):
                    seg_idx = idx_a + seg_offset
                    cur_seg = seg_data[seg_idx]
                    sub_pts = slice_polyline(r_pts, r_params, split_t[seg_offset], split_t[seg_offset + 1])
                    sub_params = compute_arc_params_pts(sub_pts, False)
                    u_a, _ = closest_u_and_dist(cur_seg['pts_a'], cur_seg['t_a'], sub_pts[0], cur_seg['closed_a'])
                    u_b, _ = closest_u_and_dist(cur_seg['pts_b'], cur_seg['t_b'], sub_pts[-1], cur_seg['closed_b'])
                    segment_rails[seg_idx].append({
                        'pts': sub_pts,
                        'params': sub_params,
                        'u_a': u_a,
                        'u_b': u_b,
                    })

        # 4. Build faces per segment
        cuts_v = scene.xloft_cuts_v
        smooth_iters = scene.xloft_smooth
        tri_to_quad = scene.xloft_tri_to_quad

        created_faces = []
        free_interior_verts = []

        for seg_idx, sd in enumerate(seg_data):
            pts_a = sd['pts_a']
            pts_b = sd['pts_b']
            t_a = sd['t_a']
            t_b = sd['t_b']
            verts_a = sd['verts_a']
            verts_b = sd['verts_b']
            closed_a = sd['closed_a']
            closed_b = sd['closed_b']
            is_closed_seg = sd['is_closed_seg']
            rails_here = segment_rails[seg_idx]

            cols = max(len(pts_a), len(pts_b))
            if is_closed_seg:
                cols = max(cols, 4)
                u_vals = [j / cols for j in range(cols)]
            else:
                cols = max(cols, 2)
                u_vals = [j / (cols - 1) for j in range(cols)]

            grid_rows = []
            for r in range(1, cuts_v):
                v_param = r / cuts_v
                row = []

                rail_u_at_v = []
                for rr in rails_here:
                    if is_closed_seg:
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
                    pa = sample_pts(pts_a, t_a, u, closed_a)
                    pb = sample_pts(pts_b, t_b, u, closed_b)
                    base_pos = pa.lerp(pb, v_param)
                    offset = eval_multi_rail_offset(rails_here, u, v_param, is_closed_seg)
                    nv = bm.verts.new(base_pos + offset)
                    row.append(nv)

                    is_pinned_by_rail = False
                    for ru in rail_u_at_v:
                        dist_u = min(abs(u - ru), 1.0 - abs(u - ru)) if is_closed_seg else abs(u - ru)
                        if dist_u <= col_tol:
                            is_pinned_by_rail = True
                            break
                    if not is_pinned_by_rail:
                        free_interior_verts.append(nv)

                grid_rows.append(row)

            row_a_wrapped = verts_a + ([verts_a[0]] if closed_a else [])
            row_b_wrapped = verts_b + ([verts_b[0]] if closed_b else [])
            t_grid = u_vals + ([1.0] if is_closed_seg else [])

            if not grid_rows:
                created_faces.extend(stitch_rows(bm, row_a_wrapped, t_a, row_b_wrapped, t_b))
            else:
                first_row = grid_rows[0] + ([grid_rows[0][0]] if is_closed_seg else [])
                created_faces.extend(stitch_rows(bm, row_a_wrapped, t_a, first_row, t_grid))

                for r in range(len(grid_rows) - 1):
                    r1 = grid_rows[r]
                    r2 = grid_rows[r + 1]
                    limit = cols if is_closed_seg else cols - 1
                    for c in range(limit):
                        c_next = (c + 1) % cols
                        quad = (r1[c], r2[c], r2[c_next], r1[c_next])
                        try:
                            created_faces.append(bm.faces.new(quad))
                        except ValueError:
                            pass

                last_row = grid_rows[-1] + ([grid_rows[-1][0]] if is_closed_seg else [])
                created_faces.extend(stitch_rows(bm, last_row, t_grid, row_b_wrapped, t_b))

        # 5. Smooth interior vertices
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
        default=10,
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
