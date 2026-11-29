bl_info = {
    "name": "CAD Sketch & Surface Suite (X-Loft + Mesh/Curve + Iman 3D)",
    "author": "Custom Addon",
    "version": (2, 6, 0),
    "blender": (3, 6, 0),
    "location": "3D View > Sidebar (N) > CAD Suite",
    "description": "CAD 2D facil + Superficies con X-Loft (Mesh/Curve, Perfiles y Rieles)",
    "category": "3D View",
}

import bisect
import json
import math
from collections import deque

import bmesh
import bpy
import gpu
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.geometry import interpolate_bezier, intersect_line_plane


BEZIER_CIRCLE_K = 0.5522847498307936


def v2(p):
    return Vector((p.x, p.y))


def v3(p):
    return Vector((p.x, p.y, 0.0))


def line_seg(p0, p1):
    d = (p1 - p0) / 3.0
    return (v2(p0), v2(p0 + d), v2(p1 - d), v2(p1))


def eval_cubic(seg, t):
    p0, h0, h1, p1 = seg
    u = 1.0 - t
    return (u * u * u) * p0 + (3.0 * u * u * t) * h0 + (3.0 * u * t * t) * h1 + (t * t * t) * p1


def eval_cubic_tangent(seg, t):
    p0, h0, h1, p1 = seg
    u = 1.0 - t
    return 3.0 * u * u * (h0 - p0) + 6.0 * u * t * (h1 - h0) + 3.0 * t * t * (p1 - h1)


def split_cubic(seg, t):
    p0, p1, p2, p3 = seg
    q0, q1, q2 = p0.lerp(p1, t), p1.lerp(p2, t), p2.lerp(p3, t)
    r0, r1 = q0.lerp(q1, t), q1.lerp(q2, t)
    s = r0.lerp(r1, t)
    return (p0, q0, r0, s), (s, r1, q2, p3)


def reverse_seg(seg):
    return (seg[3], seg[2], seg[1], seg[0])


def reverse_spline_segs(segs):
    return [reverse_seg(s) for s in reversed(segs)]


def seg_bbox(seg, pad=1e-6):
    xs = (seg[0].x, seg[1].x, seg[2].x, seg[3].x)
    ys = (seg[0].y, seg[1].y, seg[2].y, seg[3].y)
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


def seg_extent(seg):
    bb = seg_bbox(seg, pad=0.0)
    return max(bb[1] - bb[0], bb[3] - bb[2])


def bbox_overlap(a, b):
    return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2])


def _newton_refine_bezier_pair(seg_a, seg_b, ta, tb):
    for _ in range(10):
        pa, pb = eval_cubic(seg_a, ta), eval_cubic(seg_b, tb)
        f = pa - pb
        if f.length_squared < 1e-22:
            break
        da, db = eval_cubic_tangent(seg_a, ta), eval_cubic_tangent(seg_b, tb)
        det = da.x * (-db.y) - da.y * (-db.x)
        if abs(det) < 1e-14:
            break
        dt = ((-f.x) * (-db.y) - (-f.y) * (-db.x)) / det
        ds = (da.x * (-f.y) - da.y * (-f.x)) / det
        nta, ntb = ta + dt, tb + ds
        if nta < -0.05 or nta > 1.05 or ntb < -0.05 or ntb > 1.05:
            break
        ta, tb = max(0.0, min(1.0, nta)), max(0.0, min(1.0, ntb))
    pa, pb = eval_cubic(seg_a, ta), eval_cubic(seg_b, tb)
    return ta, tb, 0.5 * (pa + pb), (pa - pb).length


def bezier_cubic_intersections(seg_a, seg_b, adjacent=False, tol=1e-5):
    candidates = []

    def _recurse(sa, sb, ta0, ta1, tb0, tb1, depth):
        if not bbox_overlap(seg_bbox(sa, pad=tol), seg_bbox(sb, pad=tol)):
            return
        ea, eb = seg_extent(sa), seg_extent(sb)
        if depth >= 16 or (ea < 1e-4 and eb < 1e-4):
            candidates.append((0.5 * (ta0 + ta1), 0.5 * (tb0 + tb1)))
            return
        if ea >= eb:
            sa_l, sa_r = split_cubic(sa, 0.5)
            tm = 0.5 * (ta0 + ta1)
            _recurse(sa_l, sb, ta0, tm, tb0, tb1, depth + 1)
            _recurse(sa_r, sb, tm, ta1, tb0, tb1, depth + 1)
        else:
            sb_l, sb_r = split_cubic(sb, 0.5)
            tm = 0.5 * (tb0 + tb1)
            _recurse(sa, sb_l, ta0, ta1, tb0, tm, depth + 1)
            _recurse(sa, sb_r, ta0, ta1, tm, tb1, depth + 1)

    _recurse(seg_a, seg_b, 0.0, 1.0, 0.0, 1.0, 0)
    found = []
    for ta_seed, tb_seed in candidates:
        ta, tb, pt, err = _newton_refine_bezier_pair(seg_a, seg_b, ta_seed, tb_seed)
        if err > 5e-4:
            continue
        if adjacent and (ta < 1e-4 or ta > 1.0 - 1e-4) and (tb < 1e-4 or tb > 1.0 - 1e-4):
            continue
        if not any((pt - fp).length < 1e-4 for _, _, fp in found):
            found.append((ta, tb, pt))
    return found


def closest_t_on_cubic(seg, pt):
    n = 24
    best_t, best_d2 = 0.0, float("inf")
    for k in range(n + 1):
        t = k / n
        d2 = (eval_cubic(seg, t) - pt).length_squared
        if d2 < best_d2:
            best_d2, best_t = d2, t
    t = best_t
    for _ in range(8):
        p, d1 = eval_cubic(seg, t), eval_cubic_tangent(seg, t)
        denom = d1.length_squared
        if denom < 1e-16:
            break
        step = (p - pt).dot(d1) / denom
        t = max(0.0, min(1.0, t - step))
        if abs(step) < 1e-10:
            break
    cp = eval_cubic(seg, t)
    return t, cp, (cp - pt).length


def make_circle_segs(center, radius):
    if radius < 1e-6:
        return []
    cx, cy, r = center.x, center.y, radius
    k = BEZIER_CIRCLE_K * r
    pts = [
        (Vector((cx + r, cy)), Vector((cx + r, cy - k)), Vector((cx + r, cy + k))),
        (Vector((cx, cy + r)), Vector((cx + k, cy + r)), Vector((cx - k, cy + r))),
        (Vector((cx - r, cy)), Vector((cx - r, cy + k)), Vector((cx - r, cy - k))),
        (Vector((cx, cy - r)), Vector((cx - k, cy - r)), Vector((cx + k, cy - r))),
    ]
    return [(pts[i][0], pts[i][2], pts[(i + 1) % 4][1], pts[(i + 1) % 4][0]) for i in range(4)]


def make_arc_segs(center, radius, a0, sweep):
    if radius < 1e-6 or abs(sweep) < 1e-5:
        return []
    n_arcs = max(1, int(math.ceil(abs(sweep) / (math.pi * 0.5))))
    dtheta = sweep / n_arcs
    k = (4.0 / 3.0) * math.tan(dtheta * 0.25)
    segs = []
    for i in range(n_arcs):
        t0, t1 = a0 + i * dtheta, a0 + (i + 1) * dtheta
        u0, u1 = Vector((math.cos(t0), math.sin(t0))), Vector((math.cos(t1), math.sin(t1)))
        tan0, tan1 = Vector((-u0.y, u0.x)), Vector((-u1.y, u1.x))
        p0, p1 = center + u0 * radius, center + u1 * radius
        segs.append((p0, p0 + tan0 * (radius * k), p1 - tan1 * (radius * k), p1))
    return segs


def circumcircle_2d(a, b, c):
    d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y))
    if abs(d) < 1e-9:
        return None
    a2, b2, c2 = a.length_squared, b.length_squared, c.length_squared
    ux = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d
    uy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d
    center = Vector((ux, uy))
    return center, (a - center).length


def make_arc_3pt_segs(a, mid, b):
    cc = circumcircle_2d(a, mid, b)
    if cc is None:
        return [line_seg(a, b)]
    center, radius = cc
    a0 = math.atan2(a.y - center.y, a.x - center.x)
    am = math.atan2(mid.y - center.y, mid.x - center.x)
    ab = math.atan2(b.y - center.y, b.x - center.x)
    ccw_m, ccw_b = (am - a0) % (2.0 * math.pi), (ab - a0) % (2.0 * math.pi)
    return make_arc_segs(center, radius, a0, ccw_b if ccw_m < ccw_b else ccw_b - 2.0 * math.pi)


def make_tangent_arc_segs(p_start, tan_dir, p_end):
    chord = p_end - p_start
    if chord.length < 1e-6 or tan_dir.length < 1e-6:
        return []
    t_u = tan_dir.normalized()
    n_u = Vector((-t_u.y, t_u.x))
    denom = 2.0 * chord.dot(n_u)
    if abs(denom) < 1e-6:
        return [line_seg(p_start, p_end)]
    r_signed = chord.length_squared / denom
    center = p_start + n_u * r_signed
    a0 = math.atan2(p_start.y - center.y, p_start.x - center.x)
    a1 = math.atan2(p_end.y - center.y, p_end.x - center.x)
    rad_vec = p_start - center
    cross = rad_vec.x * t_u.y - rad_vec.y * t_u.x
    sweep = (a1 - a0) % (2.0 * math.pi) if cross >= 0.0 else ((a1 - a0) % (2.0 * math.pi)) - 2.0 * math.pi
    return make_arc_segs(center, abs(r_signed), a0, sweep)


def make_rect_segs(p0, p1):
    x0, x1 = min(p0.x, p1.x), max(p0.x, p1.x)
    y0, y1 = min(p0.y, p1.y), max(p0.y, p1.y)
    if x1 - x0 < 1e-6 or y1 - y0 < 1e-6:
        return []
    corners = [Vector((x0, y0)), Vector((x1, y0)), Vector((x1, y1)), Vector((x0, y1))]
    return [line_seg(corners[i], corners[(i + 1) % 4]) for i in range(4)]


def make_polygon_segs(center, pt_rad, n_sides):
    r = (pt_rad - center).length
    if r < 1e-6 or n_sides < 3:
        return []
    a0 = math.atan2(pt_rad.y - center.y, pt_rad.x - center.x)
    corners = [
        Vector((center.x + r * math.cos(a0 + 2.0 * math.pi * i / n_sides),
                center.y + r * math.sin(a0 + 2.0 * math.pi * i / n_sides)))
        for i in range(n_sides)
    ]
    return [line_seg(corners[i], corners[(i + 1) % n_sides]) for i in range(n_sides)]


def seg_is_straight(seg):
    p0, h0, h1, p1 = seg
    d = p1 - p0
    if d.length < 1e-9:
        return True
    dn = d.normalized()
    return ((h0 - p0) - dn * (h0 - p0).dot(dn)).length < 1e-4 * d.length and \
           ((h1 - p0) - dn * (h1 - p0).dot(dn)).length < 1e-4 * d.length


def make_offset_spline(segs, closed, dist):
    if abs(dist) < 1e-6 or not segs:
        return list(segs), closed
    if all(seg_is_straight(s) for s in segs):
        edge_lines = []
        for s in segs:
            d = s[3] - s[0]
            if d.length < 1e-9:
                continue
            tg = d.normalized()
            nrm = Vector((tg.y, -tg.x))
            edge_lines.append((s[0] + nrm * dist, s[3] + nrm * dist, tg))
        if len(edge_lines) < 2:
            tg = (segs[0][3] - segs[0][0]).normalized()
            nrm = Vector((tg.y, -tg.x))
            return [line_seg(segs[0][0] + nrm * dist, segs[0][3] + nrm * dist)], False
        corners = []
        if closed:
            for i in range(len(edge_lines)):
                a0, _, ta = edge_lines[i - 1]
                b0, _, tb = edge_lines[i]
                denom = ta.x * tb.y - ta.y * tb.x
                corners.append(b0 if abs(denom) < 1e-6 else a0 + ta * (((b0 - a0).x * tb.y - (b0 - a0).y * tb.x) / denom))
            return [line_seg(corners[i], corners[(i + 1) % len(corners)]) for i in range(len(corners))], True
        corners.append(edge_lines[0][0])
        for i in range(1, len(edge_lines)):
            a0, _, ta = edge_lines[i - 1]
            b0, _, tb = edge_lines[i]
            denom = ta.x * tb.y - ta.y * tb.x
            corners.append(b0 if abs(denom) < 1e-6 else a0 + ta * (((b0 - a0).x * tb.y - (b0 - a0).y * tb.x) / denom))
        corners.append(edge_lines[-1][1])
        return [line_seg(corners[i], corners[i + 1]) for i in range(len(corners) - 1)], False

    pts = []
    for seg in segs:
        steps = 1 if seg_is_straight(seg) else 12
        for k in range(steps):
            t = k / steps
            p, tg = eval_cubic(seg, t), eval_cubic_tangent(seg, t)
            if tg.length < 1e-9:
                tg = seg[3] - seg[0]
            tg.normalize()
            pts.append(p + Vector((tg.y, -tg.x)) * dist)
    if not closed:
        tg = eval_cubic_tangent(segs[-1], 1.0)
        if tg.length < 1e-9:
            tg = segs[-1][3] - segs[-1][0]
        tg.normalize()
        pts.append(segs[-1][3] + Vector((tg.y, -tg.x)) * dist)
    n = len(pts)
    cnt = n if closed else n - 1
    return [
        (pts[i], pts[i] + (pts[(i + 1) % n] - (pts[(i - 1) % n] if closed else pts[max(0, i - 1)])) / 6.0,
         pts[(i + 1) % n] - ((pts[(i + 2) % n] if closed else pts[min(n - 1, i + 2)]) - pts[i]) / 6.0,
         pts[(i + 1) % n])
        for i in range(cnt)
    ], closed


def rotate_mat_2d(center, angle_rad):
    return ("ROT", center, math.cos(angle_rad), math.sin(angle_rad))


def apply_xform_seg(seg, xf):
    kind = xf[0]
    if kind == "ROT":
        _, ctr, c, s = xf
        return tuple(Vector((ctr.x + (p - ctr).x * c - (p - ctr).y * s,
                             ctr.y + (p - ctr).x * s + (p - ctr).y * c)) for p in seg)
    if kind == "TRANS":
        return tuple(p + xf[1] for p in seg)
    if kind == "MIRROR":
        _, p0, dir_u = xf
        return tuple(p0 + 2.0 * dir_u * (p - p0).dot(dir_u) - (p - p0) for p in seg)
    return seg


def spline_center_2d(segs, closed):
    if not segs:
        return Vector((0.0, 0.0))
    if not closed and len(segs) >= 1 and not seg_is_straight(segs[0]):
        a, b = segs[0][0], segs[-1][3]
        m = eval_cubic(segs[len(segs) // 2], 0.5)
        cc = circumcircle_2d(a, m, b)
        if cc is not None:
            return cc[0]
    pts = []
    for s in segs:
        pts.append(eval_cubic(s, 0.0))
        pts.append(eval_cubic(s, 0.5))
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    return Vector((0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))))


def _get_constr_flags(curve_obj):
    try:
        return list(json.loads(str(curve_obj.get("cad_constr_flags", "[]"))))
    except Exception:
        return []


def read_sketch_splines(curve_obj):
    flags = _get_constr_flags(curve_obj)
    out = []
    for idx, sp in enumerate(curve_obj.data.splines):
        is_c = bool(flags[idx]) if idx < len(flags) else False
        if sp.type == 'BEZIER':
            bp = sp.bezier_points
            n = len(bp)
            if n < 2:
                continue
            closed = bool(sp.use_cyclic_u)
            cnt = n if closed else n - 1
            segs = [(v2(bp[i].co), v2(bp[i].handle_right),
                     v2(bp[(i + 1) % n].handle_left), v2(bp[(i + 1) % n].co))
                    for i in range(cnt)]
            out.append((segs, closed, is_c))
        elif sp.type == 'POLY':
            pts = sp.points
            n = len(pts)
            if n < 2:
                continue
            closed = bool(sp.use_cyclic_u)
            cnt = n if closed else n - 1
            segs = [line_seg(v2(pts[i].co), v2(pts[(i + 1) % n].co)) for i in range(cnt)]
            out.append((segs, closed, is_c))
    return out


def write_sketch_splines(curve_obj, spline_list):
    cu = curve_obj.data
    cu.resolution_u = max(48, cu.resolution_u)
    cu.splines.clear()
    flags = []
    for segs, closed, is_c in spline_list:
        if not segs:
            continue
        flags.append(bool(is_c))
        sp = cu.splines.new('BEZIER')
        sp.use_cyclic_u = closed
        sp.resolution_u = max(48, cu.resolution_u)
        n_pts = len(segs) if closed else len(segs) + 1
        if n_pts > 1:
            sp.bezier_points.add(n_pts - 1)
        bp = sp.bezier_points
        for p in bp:
            p.handle_left_type = 'FREE'
            p.handle_right_type = 'FREE'
        if closed:
            for i in range(n_pts):
                bp[i].co = v3(segs[i][0])
                bp[i].handle_right = v3(segs[i][1])
                bp[i].handle_left = v3(segs[i - 1][2])
        else:
            bp[0].co = v3(segs[0][0])
            bp[0].handle_right = v3(segs[0][1])
            bp[0].handle_left = v3(segs[0][0] - (segs[0][1] - segs[0][0]))
            for i in range(1, n_pts - 1):
                bp[i].co = v3(segs[i][0])
                bp[i].handle_left = v3(segs[i - 1][2])
                bp[i].handle_right = v3(segs[i][1])
            bp[-1].co = v3(segs[-1][3])
            bp[-1].handle_left = v3(segs[-1][2])
            bp[-1].handle_right = v3(segs[-1][3] + (segs[-1][3] - segs[-1][2]))
    curve_obj["cad_constr_flags"] = json.dumps(flags)
    if curve_obj.cad_selected_part >= len(flags):
        curve_obj.cad_selected_part = len(flags) - 1 if flags else -1


def serialize_splines(spline_list):
    return json.dumps([
        {"c": bool(cl), "x": bool(ic), "s": [[[p.x, p.y] for p in seg] for seg in segs]}
        for segs, cl, ic in spline_list
    ])


def deserialize_splines(payload):
    return [
        ([tuple(Vector((pt[0], pt[1])) for pt in seg) for seg in item["s"]],
         bool(item["c"]), bool(item.get("x", False)))
        for item in json.loads(payload)
    ]


def push_sketch_history(curve_obj, label):
    if curve_obj is None or curve_obj.type != 'CURVE':
        return
    hist, idx = curve_obj.cad_history, curve_obj.cad_history_idx
    while len(hist) - 1 > idx:
        hist.remove(len(hist) - 1)
    payload = serialize_splines(read_sketch_splines(curve_obj))
    if len(hist) > 0 and hist[-1].payload == payload:
        return
    it = hist.add()
    it.label, it.payload = label, payload
    if len(hist) > 60:
        hist.remove(0)
    curve_obj.cad_history_idx = len(hist) - 1


def restore_sketch_history(curve_obj, new_idx):
    hist = curve_obj.cad_history
    if not (0 <= new_idx < len(hist)):
        return False
    write_sketch_splines(curve_obj, deserialize_splines(hist[new_idx].payload))
    curve_obj.cad_history_idx = new_idx
    return True


def weld_open_splines(spline_list, tol=5e-4):
    closed_list = [(segs, True, ic) for segs, cl, ic in spline_list if cl and segs]
    open_list = [(list(segs), ic) for segs, cl, ic in spline_list if not cl and segs]

    def _valence_at(pt, ic_ref):
        cnt = 0
        for segs, ic in open_list:
            if ic != ic_ref:
                continue
            if (segs[0][0] - pt).length <= tol:
                cnt += 1
            if (segs[-1][3] - pt).length <= tol:
                cnt += 1
        return cnt

    changed = True
    while changed:
        changed = False
        for i in range(len(open_list)):
            a, ic_a = open_list[i]
            a_s, a_e = a[0][0], a[-1][3]
            if len(a) >= 2 and (a_s - a_e).length <= tol and _valence_at(a_s, ic_a) == 2:
                mid = 0.5 * (a_s + a_e)
                a[0] = (mid, a[0][1], a[0][2], a[0][3])
                a[-1] = (a[-1][0], a[-1][1], a[-1][2], mid)
                closed_list.append((a, True, ic_a))
                open_list.pop(i)
                changed = True
                break

            merged = False
            for j in range(i + 1, len(open_list)):
                b, ic_b = open_list[j]
                if ic_a != ic_b:
                    continue
                b_s, b_e = b[0][0], b[-1][3]
                if (a_e - b_s).length <= tol and _valence_at(a_e, ic_a) == 2:
                    mid = 0.5 * (a_e + b_s)
                    a[-1] = (a[-1][0], a[-1][1], a[-1][2], mid)
                    b[0] = (mid, b[0][1], b[0][2], b[0][3])
                    open_list[i] = (a + b, ic_a)
                    open_list.pop(j)
                    merged = True
                    break
                if (a_e - b_e).length <= tol and _valence_at(a_e, ic_a) == 2:
                    rb = reverse_spline_segs(b)
                    mid = 0.5 * (a_e + rb[0][0])
                    a[-1] = (a[-1][0], a[-1][1], a[-1][2], mid)
                    rb[0] = (mid, rb[0][1], rb[0][2], rb[0][3])
                    open_list[i] = (a + rb, ic_a)
                    open_list.pop(j)
                    merged = True
                    break
                if (a_s - b_e).length <= tol and _valence_at(a_s, ic_a) == 2:
                    mid = 0.5 * (b_e + a_s)
                    b[-1] = (b[-1][0], b[-1][1], b[-1][2], mid)
                    a[0] = (mid, a[0][1], a[0][2], a[0][3])
                    open_list[i] = (b + a, ic_a)
                    open_list.pop(j)
                    merged = True
                    break
                if (a_s - b_s).length <= tol and _valence_at(a_s, ic_a) == 2:
                    rb = reverse_spline_segs(b)
                    mid = 0.5 * (rb[-1][3] + a_s)
                    rb[-1] = (rb[-1][0], rb[-1][1], rb[-1][2], mid)
                    a[0] = (mid, a[0][1], a[0][2], a[0][3])
                    open_list[i] = (rb + a, ic_a)
                    open_list.pop(j)
                    merged = True
                    break
            if merged:
                changed = True
                break

    return closed_list + [(segs, False, ic) for segs, ic in open_list]


def compute_all_intersections(spline_list):
    n_sp = len(spline_list)
    per_spline = [[] for _ in range(n_sp)]
    pts = []

    for ia in range(n_sp):
        segs_a, cl_a, _ = spline_list[ia]
        for ib in range(ia, n_sp):
            segs_b, _, _ = spline_list[ib]
            for sa_i, seg_a in enumerate(segs_a):
                jb_start = sa_i + 1 if ia == ib else 0
                for sb_i in range(jb_start, len(segs_b)):
                    adj = (ia == ib) and (
                        sb_i == sa_i + 1 or (cl_a and sa_i == 0 and sb_i == len(segs_a) - 1)
                    )
                    for ta, tb, pt in bezier_cubic_intersections(seg_a, segs_b[sb_i], adjacent=adj):
                        per_spline[ia].append(sa_i + ta)
                        per_spline[ib].append(sb_i + tb)
                        pts.append(pt)

    for ia in range(n_sp):
        segs_a, cl_a, _ = spline_list[ia]
        if cl_a or not segs_a:
            continue
        for ep in (segs_a[0][0], segs_a[-1][3]):
            for ib in range(n_sp):
                if ia == ib:
                    continue
                for sb_i, seg_b in enumerate(spline_list[ib][0]):
                    t_b, cp, dist = closest_t_on_cubic(seg_b, ep)
                    if dist < 5e-4:
                        per_spline[ib].append(sb_i + t_b)
                        pts.append(cp)

    for idx in range(n_sp):
        clean = []
        for u in sorted(per_spline[idx]):
            if not clean or abs(u - clean[-1]) > 1e-4:
                clean.append(u)
        segs, cl, _ = spline_list[idx]
        if cl and len(clean) >= 2 and abs((clean[0] + len(segs)) - clean[-1]) < 1e-4:
            clean.pop()
        per_spline[idx] = clean
    return per_spline, pts


def extract_subspline(segs, u_a, u_b):
    if u_b - u_a < 1e-6:
        return []
    sa = int(math.floor(u_a))
    ta = u_a - sa
    if ta > 1.0 - 1e-7:
        sa += 1
        ta = 0.0
    sb = int(math.floor(u_b))
    tb = u_b - sb
    if tb < 1e-7 and sb > sa:
        sb -= 1
        tb = 1.0
    sa = max(0, min(len(segs) - 1, sa))
    sb = max(sa, min(len(segs) - 1, sb))

    if sa == sb:
        seg = segs[sa]
        if ta > 1e-7:
            _, seg = split_cubic(seg, ta)
            tb_adj = (tb - ta) / max(1e-12, 1.0 - ta)
        else:
            tb_adj = tb
        if tb_adj < 1.0 - 1e-7:
            seg, _ = split_cubic(seg, tb_adj)
        return [seg]

    out = []
    first = segs[sa]
    if ta > 1e-7:
        _, first = split_cubic(first, ta)
    out.append(first)
    for k in range(sa + 1, sb):
        out.append(segs[k])
    last = segs[sb]
    if tb < 1.0 - 1e-7:
        last, _ = split_cubic(last, tb)
    out.append(last)
    return out


def find_trim_target(spline_list, per_spline_hits, mouse_2d, max_dist):
    best = (max_dist, None, None)
    for sp_idx, (segs, _cl, _ic) in enumerate(spline_list):
        for seg_i, seg in enumerate(segs):
            t, _cp, d = closest_t_on_cubic(seg, mouse_2d)
            if d < best[0]:
                best = (d, sp_idx, seg_i + t)
    if best[1] is None:
        return None

    sp_idx, u_hit = best[1], best[2]
    segs, closed, is_c = spline_list[sp_idx]
    n_segs = len(segs)
    hits = per_spline_hits[sp_idx]

    if closed:
        if len(hits) < 2:
            return {"sp_idx": sp_idx, "preview_segs": segs, "mode": 'DELETE_WHOLE'}
        idx_next = next((i for i, uh in enumerate(hits) if uh > u_hit), None)
        if idx_next is None or idx_next == 0:
            del_segs = extract_subspline(segs + segs, hits[-1], hits[0] + n_segs)
            keep_segs = extract_subspline(segs, hits[0], hits[-1])
        else:
            del_segs = extract_subspline(segs, hits[idx_next - 1], hits[idx_next])
            keep_segs = extract_subspline(segs + segs, hits[idx_next], hits[idx_next - 1] + n_segs)
        return {
            "sp_idx": sp_idx,
            "preview_segs": del_segs,
            "mode": 'REPLACE',
            "replacements": [(keep_segs, False, is_c)] if keep_segs else [],
        }

    u_left, u_right = 0.0, float(n_segs)
    for uh in hits:
        if uh < u_hit - 1e-4:
            u_left = uh
        elif uh > u_hit + 1e-4:
            u_right = uh
            break
    del_segs = extract_subspline(segs, u_left, u_right)
    reps = []
    if u_left > 1e-4:
        sa = extract_subspline(segs, 0.0, u_left)
        if sa:
            reps.append((sa, False, is_c))
    if u_right < n_segs - 1e-4:
        sb = extract_subspline(segs, u_right, float(n_segs))
        if sb:
            reps.append((sb, False, is_c))
    return {"sp_idx": sp_idx, "preview_segs": del_segs, "mode": 'REPLACE', "replacements": reps}


def _flatten_loop_poly(segs, samples_per_seg=24):
    poly = []
    for seg in segs:
        n = 1 if seg_is_straight(seg) else samples_per_seg
        for k in range(n):
            poly.append(eval_cubic(seg, k / n))
    return poly


def _point_in_poly_2d(pt, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if ((a.y > pt.y) != (b.y > pt.y)) and (
            pt.x < (b.x - a.x) * (pt.y - a.y) / (b.y - a.y + 1e-30) + a.x
        ):
            inside = not inside
    return inside


def _split_closed_loop_at_hits(segs, hits):
    n = len(segs)
    if not hits:
        return [(list(segs), True)]
    if len(hits) == 1:
        sub = extract_subspline(segs + segs, hits[0], hits[0] + n)
        return [(sub, False)] if sub else []
    pieces = []
    for i in range(len(hits)):
        ua = hits[i]
        ub = hits[i + 1] if i + 1 < len(hits) else hits[0] + n
        sub = extract_subspline(segs + segs, ua, ub)
        if sub:
            pieces.append((sub, False))
    return pieces


def _subarc_midpoint(segs):
    return eval_cubic(segs[len(segs) // 2], 0.5)


def boolean_2d_curves(spline_list, op_mode):
    closed_idx = [i for i, (_s, cl, ic) in enumerate(spline_list) if cl and not ic]
    if len(closed_idx) < 2:
        raise ValueError("Se necesitan al menos 2 contornos cerrados para unir/recortar.")
    others = [spline_list[i] for i in range(len(spline_list)) if i not in closed_idx]
    loops = [spline_list[i][0] for i in closed_idx]
    polys = [_flatten_loop_poly(lp) for lp in loops]

    hits_per_loop = [[] for _ in loops]
    for ia in range(len(loops)):
        for ib in range(ia + 1, len(loops)):
            for sa_i, sa in enumerate(loops[ia]):
                for sb_i, sb in enumerate(loops[ib]):
                    for ta, tb, _pt in bezier_cubic_intersections(sa, sb, adjacent=False):
                        hits_per_loop[ia].append(sa_i + ta)
                        hits_per_loop[ib].append(sb_i + tb)

    for idx in range(len(loops)):
        clean = []
        for u in sorted(hits_per_loop[idx]):
            if not clean or abs(u - clean[-1]) > 1e-4:
                clean.append(u)
        if len(clean) >= 2 and abs((clean[0] + len(loops[idx])) - clean[-1]) < 1e-4:
            clean.pop()
        hits_per_loop[idx] = clean

    kept_pieces = []
    if op_mode == 'UNION':
        for idx, segs in enumerate(loops):
            for sub, is_cl in _split_closed_loop_at_hits(segs, hits_per_loop[idx]):
                mid = _subarc_midpoint(sub)
                if not any(_point_in_poly_2d(mid, polys[j]) for j in range(len(loops)) if j != idx):
                    kept_pieces.append((sub, is_cl, False))
    elif op_mode == 'DIFF':
        cutter_idx = len(loops) - 1
        cutter_poly = polys[cutter_idx]
        for idx in range(cutter_idx):
            for sub, is_cl in _split_closed_loop_at_hits(loops[idx], hits_per_loop[idx]):
                if not _point_in_poly_2d(_subarc_midpoint(sub), cutter_poly):
                    kept_pieces.append((sub, is_cl, False))
        for sub, is_cl in _split_closed_loop_at_hits(loops[cutter_idx], hits_per_loop[cutter_idx]):
            mid = _subarc_midpoint(sub)
            if any(_point_in_poly_2d(mid, polys[j]) for j in range(cutter_idx)):
                kept_pieces.append((reverse_spline_segs(sub), is_cl, False))
    elif op_mode == 'INTERSECT':
        for idx, segs in enumerate(loops):
            for sub, is_cl in _split_closed_loop_at_hits(segs, hits_per_loop[idx]):
                mid = _subarc_midpoint(sub)
                if all(_point_in_poly_2d(mid, polys[j]) for j in range(len(loops)) if j != idx):
                    kept_pieces.append((sub, is_cl, False))

    return weld_open_splines(kept_pieces, tol=5e-4) + others


def find_fillet_corner(spline_list, mouse_2d, radius, max_dist):
    best = (max_dist, None, None)
    for sp_idx, (segs, closed, is_c) in enumerate(spline_list):
        if len(segs) < 2:
            continue
        for i in range(0 if closed else 1, len(segs)):
            d = (segs[i][0] - mouse_2d).length
            if d < best[0]:
                best = (d, sp_idx, i)
    if best[1] is None:
        return None
    sp_idx, corner_i = best[1], best[2]
    segs, closed, is_c = spline_list[sp_idx]
    prev_i = (corner_i - 1) % len(segs)
    seg_in, seg_out = segs[prev_i], segs[corner_i]
    v_pt = seg_out[0]
    u_in = (seg_in[2] - v_pt) if (seg_in[2] - v_pt).length > 1e-7 else (seg_in[0] - v_pt)
    u_out = (seg_out[1] - v_pt) if (seg_out[1] - v_pt).length > 1e-7 else (seg_out[3] - v_pt)
    if u_in.length < 1e-7 or u_out.length < 1e-7:
        return None
    u_in.normalize()
    u_out.normalize()
    alpha = math.acos(max(-1.0, min(1.0, u_in.dot(u_out))))
    if alpha < math.radians(2.0) or alpha > math.radians(178.0):
        return None
    len_in, len_out = (seg_in[3] - seg_in[0]).length, (seg_out[3] - seg_out[0]).length
    d_trim = min(radius / math.tan(0.5 * alpha), 0.45 * min(len_in, len_out))
    if d_trim < 1e-5:
        return None
    r_eff = d_trim * math.tan(0.5 * alpha)
    k = (4.0 / 3.0) * r_eff * math.tan(0.25 * (math.pi - alpha))
    t1, t2 = v_pt + u_in * d_trim, v_pt + u_out * d_trim
    arc_seg = (t1, t1 - u_in * k, t2 - u_out * k, t2)
    new_in = line_seg(seg_in[0], t1) if seg_is_straight(seg_in) else split_cubic(seg_in, max(0.02, min(0.98, 1.0 - d_trim / max(1e-9, len_in))))[0]
    new_out = line_seg(t2, seg_out[3]) if seg_is_straight(seg_out) else split_cubic(seg_out, max(0.02, min(0.98, d_trim / max(1e-9, len_out))))[1]
    new_segs = list(segs)
    new_segs[prev_i], new_segs[corner_i] = new_in, new_out
    if corner_i == 0 and closed:
        new_segs.append(arc_seg)
    else:
        new_segs.insert(corner_i, arc_seg)
    return {"sp_idx": sp_idx, "arc_seg": arc_seg, "new_spline": (new_segs, closed, is_c)}


def find_nearest_spline(spline_list, mouse_2d, max_dist):
    best = (max_dist, None, None, None)
    for sp_idx, (segs, _cl, _ic) in enumerate(spline_list):
        for seg_i, seg in enumerate(segs):
            t, _cp, d = closest_t_on_cubic(seg, mouse_2d)
            if d < best[0]:
                best = (d, sp_idx, seg_i, t)
    return best[1], best[2], best[3]


def world_to_sketch_2d(sketch_obj, world_pt):
    local = sketch_obj.matrix_world.inverted() @ world_pt
    return Vector((local.x, local.y))


def get_object_center_2d_in_sketch(sketch_obj, center_obj, center_type='GEOM'):
    if center_obj is None:
        return Vector((0.0, 0.0))
    if center_type == 'GEOM' and center_obj.type == 'MESH' and len(center_obj.bound_box) == 8:
        local_ctr = sum((Vector(c) for c in center_obj.bound_box), Vector((0, 0, 0))) / 8.0
        world_pt = center_obj.matrix_world @ local_ctr
    else:
        world_pt = center_obj.matrix_world.translation
    return world_to_sketch_2d(sketch_obj, world_pt)


def collect_magnetic_snaps(context, sketch_obj, spline_list, intersection_pts):
    snaps = []
    if context is not None and context.scene is not None:
        snaps.append((world_to_sketch_2d(sketch_obj, context.scene.cursor.location), 'CURSOR'))
    snaps.append((Vector((0.0, 0.0)), 'ORIGIN'))
    for pt in intersection_pts:
        snaps.append((pt, 'INTERSECT'))
    for segs, closed, _ic in spline_list:
        snaps.append((spline_center_2d(segs, closed), 'CENTER'))
        for seg in segs:
            snaps.append((seg[0], 'VERTEX'))
            snaps.append((seg[3], 'VERTEX'))
            snaps.append((eval_cubic(seg, 0.5), 'MIDPOINT'))
    base = sketch_obj.cad_base_obj
    if base is not None and base.type == 'MESH':
        to_sk = sketch_obj.matrix_world.inverted() @ base.matrix_world
        for v in base.data.vertices:
            p = to_sk @ v.co
            if abs(p.z) < 0.05:
                snaps.append((Vector((p.x, p.y)), 'VERTEX'))
    return snaps


_SNAP_PRIORITY = {
    'CURSOR': 0.85, 'CENTER': 0.85, 'INTERSECT': 0.9,
    'ORIGIN': 0.9, 'VERTEX': 1.0, 'MIDPOINT': 1.15,
}
_SNAP_LABELS = {
    'CURSOR': "Cursor 3D", 'CENTER': "Centro", 'INTERSECT': "Interseccion",
    'ORIGIN': "Origen (0,0)", 'VERTEX': "Vertice", 'MIDPOINT': "Punto Medio",
}


def snap_point_magnetic(raw_2d, snap_items, snap_radius, enabled=True):
    if not enabled:
        return raw_2d, None
    best_pt, best_kind, best_score = None, None, snap_radius
    for sp, kind in snap_items:
        d = (sp - raw_2d).length
        if d <= snap_radius:
            score = d * _SNAP_PRIORITY.get(kind, 1.0)
            if score < best_score:
                best_score, best_pt, best_kind = score, sp, kind
    return (best_pt.copy(), best_kind) if best_pt is not None else (raw_2d, None)


def raycast_sketch_plane(context, event, sketch_obj):
    ro = region_2d_to_origin_3d(context.region, context.region_data, (event.mouse_region_x, event.mouse_region_y))
    rv = region_2d_to_vector_3d(context.region, context.region_data, (event.mouse_region_x, event.mouse_region_y))
    mw = sketch_obj.matrix_world
    hit = intersect_line_plane(ro, ro + rv * 1000.0, mw.translation, (mw.to_3x3() @ Vector((0, 0, 1))).normalized())
    if hit is None:
        return None
    local = mw.inverted() @ hit
    return Vector((local.x, local.y))


def _uniform_shader():
    return gpu.shader.from_builtin('UNIFORM_COLOR' if bpy.app.version >= (4, 0, 0) else '3D_UNIFORM_COLOR')


def _draw_persistent_selection_3d():
    try:
        ctx = bpy.context
        if ctx is None or ctx.scene is None:
            return
        sk = ctx.scene.cad_sketch
        if sk is None or sk.name not in bpy.data.objects or sk.type != 'CURVE':
            return
        splines = read_sketch_splines(sk)
        mw = sk.matrix_world
        shader = _uniform_shader()
        gpu.state.blend_set('ALPHA')

        if ctx.scene.cad_snap_enabled:
            c_pts = [mw @ v3(spline_center_2d(s, cl)) for s, cl, _ in splines]
            if c_pts:
                gpu.state.point_size_set(6.0)
                shader.bind()
                shader.uniform_float("color", (1.0, 0.35, 0.9, 0.75))
                batch_for_shader(shader, 'POINTS', {"pos": c_pts}).draw(shader)

        idx = sk.cad_selected_part
        if 0 <= idx < len(splines):
            segs, _cl, _ic = splines[idx]
            pts = []
            for seg in segs:
                prev = mw @ v3(eval_cubic(seg, 0.0))
                for k in range(1, 21):
                    cur = mw @ v3(eval_cubic(seg, k / 20.0))
                    pts.extend((prev, cur))
                    prev = cur
            if pts:
                gpu.state.line_width_set(4.0)
                shader.bind()
                shader.uniform_float("color", (0.15, 0.9, 1.0, 0.95))
                batch_for_shader(shader, 'LINES', {"pos": pts}).draw(shader)

        gpu.state.line_width_set(1.0)
        gpu.state.point_size_set(1.0)
        gpu.state.blend_set('NONE')
    except Exception:
        pass


def _draw_callback_3d(op, context):
    if op.sketch_obj is None:
        return
    shader = _uniform_shader()
    mw = op.sketch_obj.matrix_world
    gpu.state.blend_set('ALPHA')

    constr_pts = []
    for segs, _cl, is_c in op.spline_list:
        if not is_c:
            continue
        for seg in segs:
            prev = mw @ v3(eval_cubic(seg, 0.0))
            for k in range(1, 13):
                cur = mw @ v3(eval_cubic(seg, k / 12.0))
                constr_pts.extend((prev, cur))
                prev = cur
    if constr_pts:
        gpu.state.line_width_set(2.0)
        shader.bind()
        shader.uniform_float("color", (1.0, 0.55, 0.1, 0.85))
        batch_for_shader(shader, 'LINES', {"pos": constr_pts}).draw(shader)

    if op.preview_segs:
        line_pts = []
        for seg in op.preview_segs:
            prev = mw @ v3(eval_cubic(seg, 0.0))
            for k in range(1, 21):
                cur = mw @ v3(eval_cubic(seg, k / 20.0))
                line_pts.extend((prev, cur))
                prev = cur
        if line_pts:
            gpu.state.line_width_set(4.5 if op.tool in {'TRIM', 'SELECT_PART'} else 2.5)
            shader.bind()
            col = (1.0, 0.2, 0.2, 0.95) if op.tool == 'TRIM' else ((0.1, 1.0, 0.8, 0.95) if op.tool == 'SELECT_PART' else (1.0, 0.85, 0.15, 0.95))
            shader.uniform_float("color", col)
            batch_for_shader(shader, 'LINES', {"pos": line_pts}).draw(shader)

    if op.tool == 'TRIM' and op.inter_pts:
        gpu.state.point_size_set(9.0)
        shader.bind()
        shader.uniform_float("color", (1.0, 0.9, 0.1, 1.0))
        batch_for_shader(shader, 'POINTS', {"pos": [mw @ v3(p) for p in op.inter_pts]}).draw(shader)

    if op.clicked_pts:
        gpu.state.point_size_set(8.0)
        shader.bind()
        shader.uniform_float("color", (0.2, 0.85, 1.0, 1.0))
        batch_for_shader(shader, 'POINTS', {"pos": [mw @ v3(p) for p in op.clicked_pts]}).draw(shader)

    if op.snapped_pt is not None:
        kind = op.snap_kind
        snap_colors = {
            'CURSOR': (1.0, 0.25, 0.25, 1.0), 'CENTER': (1.0, 0.3, 0.95, 1.0),
            'INTERSECT': (1.0, 0.9, 0.1, 1.0), 'ORIGIN': (1.0, 0.6, 0.1, 1.0),
            'VERTEX': (0.1, 1.0, 0.4, 1.0), 'MIDPOINT': (0.2, 0.85, 1.0, 1.0),
        }
        gpu.state.point_size_set(14.0 if kind is not None else 7.0)
        shader.bind()
        shader.uniform_float("color", snap_colors.get(kind, (1.0, 1.0, 1.0, 0.7)))
        batch_for_shader(shader, 'POINTS', {"pos": [mw @ v3(op.snapped_pt)]}).draw(shader)

    gpu.state.line_width_set(1.0)
    gpu.state.point_size_set(1.0)
    gpu.state.blend_set('NONE')


def get_target_splines_for_op(sketch_obj, spline_list):
    idx = sketch_obj.cad_selected_part
    if 0 <= idx < len(spline_list):
        return [spline_list[idx]]
    non_c = [sp for sp in spline_list if not sp[2]]
    return non_c if non_c else list(spline_list)


def compute_circular_pattern_splines(sc, sketch_obj, spline_list, center_2d):
    qty = max(2, sc.cad_pat_qty)
    tot = math.radians(sc.cad_pat_angle_deg)
    full_360 = abs(abs(sc.cad_pat_angle_deg) - 360.0) < 1e-3
    step = tot / qty if full_360 else tot / max(1, qty - 1)
    start_a = -0.5 * tot if (sc.cad_pat_centered and not full_360) else 0.0
    targets = get_target_splines_for_op(sketch_obj, spline_list)
    out_splines, preview = [], []
    for k in range(1, qty):
        ang = start_a + k * step
        xf = rotate_mat_2d(center_2d, ang)
        for segs, cl, ic in targets:
            ns = [apply_xform_seg(s, xf) for s in segs]
            out_splines.append((ns, cl, ic))
            preview.extend(ns)
    return out_splines, preview


def compute_rect_pattern_splines(sc, sketch_obj, spline_list):
    q1, q2 = max(1, sc.cad_rect_q1), max(1, sc.cad_rect_q2)
    s1, s2 = sc.cad_rect_s1, sc.cad_rect_s2
    ang = math.radians(sc.cad_rect_angle)
    d1 = Vector((math.cos(ang), math.sin(ang)))
    d2 = Vector((-d1.y, d1.x))
    off1 = -0.5 * (q1 - 1) * s1 if sc.cad_rect_c1 else 0.0
    off2 = -0.5 * (q2 - 1) * s2 if sc.cad_rect_c2 else 0.0
    targets = get_target_splines_for_op(sketch_obj, spline_list)
    out_splines, preview = [], []
    for i in range(q1):
        for j in range(q2):
            delta = d1 * (off1 + i * s1) + d2 * (off2 + j * s2)
            if delta.length < 1e-6:
                continue
            xf = ("TRANS", delta)
            for segs, cl, ic in targets:
                ns = [apply_xform_seg(s, xf) for s in segs]
                out_splines.append((ns, cl, ic))
                preview.extend(ns)
    return out_splines, preview


_NUM_KEY_MAP = {
    'ZERO': '0', 'NUMPAD_0': '0', 'ONE': '1', 'NUMPAD_1': '1',
    'TWO': '2', 'NUMPAD_2': '2', 'THREE': '3', 'NUMPAD_3': '3',
    'FOUR': '4', 'NUMPAD_4': '4', 'FIVE': '5', 'NUMPAD_5': '5',
    'SIX': '6', 'NUMPAD_6': '6', 'SEVEN': '7', 'NUMPAD_7': '7',
    'EIGHT': '8', 'NUMPAD_8': '8', 'NINE': '9', 'NUMPAD_9': '9',
    'PERIOD': '.', 'NUMPAD_PERIOD': '.', 'MINUS': '-', 'NUMPAD_MINUS': '-',
}


class CAD_OT_sketch_tool(bpy.types.Operator):
    bl_idname = "cad.sketch_tool"
    bl_label = "Herramienta Sketch CAD"
    bl_options = {'REGISTER', 'UNDO'}

    tool: EnumProperty(
        name="Herramienta",
        items=[
            ('SELECT_PART', "Seleccionar Parte", ""),
            ('LINE', "Linea / Polilinea", ""),
            ('CIRCLE_CENTER', "Circulo Centro", ""),
            ('CIRCLE_2PT', "Circulo 2 Puntos", ""),
            ('CIRCLE_3PT', "Circulo 3 Puntos", ""),
            ('ARC_3PT', "Arco 3 Puntos", ""),
            ('ARC_CENTER', "Arco Centro", ""),
            ('ARC_TANGENT', "Arco Tangente", ""),
            ('RECT_2PT', "Rectangulo 2 Esquinas", ""),
            ('RECT_CENTER', "Rectangulo Centro", ""),
            ('POLYGON', "Poligono N-lados", ""),
            ('TRIM', "Trim (Recortar + Unir)", ""),
            ('FILLET', "Fillet 2D (Redondeo)", ""),
            ('OFFSET', "Offset (Desfase)", ""),
            ('MIRROR', "Mirror (Espejo)", ""),
            ('CIRCULAR_PAT', "Circular Pattern", ""),
            ('RECT_PAT', "Rectangular Pattern", ""),
        ],
        default='CIRCLE_CENTER',
    )

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return context.area.type == 'VIEW_3D' and sk is not None and sk.type == 'CURVE'

    def _refresh_cache(self, context):
        self.spline_list = read_sketch_splines(self.sketch_obj)
        self.per_hits, self.inter_pts = compute_all_intersections(self.spline_list)
        self.snap_items = collect_magnetic_snaps(context, self.sketch_obj, self.spline_list, self.inter_pts)

    def _snap_rad(self, context):
        return max(0.015, 0.03 * context.region_data.view_distance * context.scene.cad_snap_strength)

    def _snap_tag(self):
        return (" | IMAN [%s]" % _SNAP_LABELS[self.snap_kind]) if self.snap_kind else ""

    def _find_open_endpoint_tangent(self, pt, rad):
        best = (rad, None, None)
        for segs, closed, _ in self.spline_list:
            if closed or not segs:
                continue
            d_end = (segs[-1][3] - pt).length
            if d_end < best[0]:
                t = eval_cubic_tangent(segs[-1], 1.0)
                if t.length < 1e-7:
                    t = segs[-1][3] - segs[-1][0]
                best = (d_end, segs[-1][3].copy(), t.normalized())
            d_st = (segs[0][0] - pt).length
            if d_st < best[0]:
                t = -eval_cubic_tangent(segs[0], 0.0)
                if t.length < 1e-7:
                    t = segs[0][0] - segs[0][3]
                best = (d_st, segs[0][0].copy(), t.normalized())
        return best[1], best[2]

    def _effective_pt_from_num(self, cur_2d):
        if not self.num_buf or not self.clicked_pts:
            return cur_2d
        try:
            val = float(self.num_buf)
        except ValueError:
            return cur_2d
        p_ref = self.clicked_pts[-1]
        d = cur_2d - p_ref
        dir_u = d.normalized() if d.length > 1e-6 else Vector((1.0, 0.0))
        if self.tool in {'CIRCLE_CENTER', 'CIRCLE_2PT', 'POLYGON', 'LINE'}:
            return p_ref + dir_u * abs(val)
        if self.tool in {'RECT_2PT', 'RECT_CENTER'}:
            return Vector((p_ref.x + (1.0 if d.x >= 0 else -1.0) * abs(val),
                           p_ref.y + (1.0 if d.y >= 0 else -1.0) * abs(val)))
        return cur_2d

    def _build_preview(self, context, cur_2d, shift_held):
        sc = context.scene
        pts = self.clicked_pts
        self.preview_segs, self.trim_info, self.fillet_info, self.pending_splines = [], None, None, []
        stag = self._snap_tag()
        num_txt = (" | Medida: %s_" % self.num_buf) if self.num_buf else ""

        if self.tool == 'SELECT_PART':
            sp_idx, _, _ = find_nearest_spline(self.spline_list, cur_2d, self._snap_rad(context) * 2.0)
            if sp_idx is not None:
                self.preview_segs = self.spline_list[sp_idx][0]
                context.area.header_text_set("SELECCIONAR PARTE: Clic para elegir Parte %d | Esc: Salir" % (sp_idx + 1))
            else:
                context.area.header_text_set("SELECCIONAR PARTE: Pasa sobre una curva | Esc: Salir")
            return
        if self.tool == 'TRIM':
            info = find_trim_target(self.spline_list, self.per_hits, cur_2d, self._snap_rad(context) * 1.5)
            if info is not None:
                self.trim_info, self.preview_segs = info, info["preview_segs"]
                context.area.header_text_set("TRIM: Clic para recortar y unir | Esc: Salir")
            else:
                context.area.header_text_set("TRIM: Pasa sobre un borde a recortar | Esc: Salir")
            return
        if self.tool == 'FILLET':
            info = find_fillet_corner(self.spline_list, cur_2d, sc.cad_fillet_radius, self._snap_rad(context) * 2.0)
            if info is not None:
                self.fillet_info, self.preview_segs = info, [info["arc_seg"]]
            context.area.header_text_set("FILLET R=%.3fm (Rueda cambia R) | Clic en esquina" % sc.cad_fillet_radius)
            return
        if self.tool == 'OFFSET':
            sp_idx, _, _ = find_nearest_spline(self.spline_list, cur_2d, self._snap_rad(context) * 2.0)
            if sp_idx is not None:
                segs, cl, ic = self.spline_list[sp_idx]
                ns, ncl = make_offset_spline(segs, cl, sc.cad_offset_dist)
                if ns:
                    self.preview_segs, self.pending_splines = ns, [(ns, ncl, ic)]
            context.area.header_text_set("OFFSET D=%.3fm (Rueda cambia D) | Clic en curva" % sc.cad_offset_dist)
            return
        if self.tool == 'CIRCULAR_PAT':
            out_sp, prev = compute_circular_pattern_splines(sc, self.sketch_obj, self.spline_list, cur_2d)
            self.preview_segs, self.pending_splines = prev, out_sp
            context.area.header_text_set("PATRON CIRCULAR (%d copias): Clic para fijar Centro%s" % (sc.cad_pat_qty, stag))
            return
        if self.tool == 'RECT_PAT':
            out_sp, prev = compute_rect_pattern_splines(sc, self.sketch_obj, self.spline_list)
            self.preview_segs, self.pending_splines = prev, out_sp
            context.area.header_text_set("PATRON RECTANGULAR (%dx%d): Clic para aplicar" % (sc.cad_rect_q1, sc.cad_rect_q2))
            return
        if self.tool == 'MIRROR':
            if not pts:
                context.area.header_text_set("MIRROR: Clic 1er punto del eje%s" % stag)
                return
            p0 = pts[0]
            if shift_held:
                d = cur_2d - p0
                cur_2d = Vector((cur_2d.x, p0.y)) if abs(d.x) >= abs(d.y) else Vector((p0.x, cur_2d.y))
            d_ax = cur_2d - p0
            self.preview_segs = [line_seg(p0, cur_2d)]
            if d_ax.length > 1e-6:
                xf = ("MIRROR", p0, d_ax.normalized())
                for segs, cl, ic in get_target_splines_for_op(self.sketch_obj, self.spline_list):
                    ns = reverse_spline_segs([apply_xform_seg(s, xf) for s in segs])
                    self.pending_splines.append((ns, cl, ic))
                    self.preview_segs.extend(ns)
            context.area.header_text_set("MIRROR: Clic 2do punto del eje%s" % stag)
            return

        if not pts:
            context.area.header_text_set("CAD [%s]: Clic 1er punto%s | Esc: Salir" % (self.tool, stag))
            return

        cur_2d = self._effective_pt_from_num(cur_2d)
        p0 = pts[0]
        if self.tool == 'LINE':
            p_last = pts[-1]
            if shift_held:
                d = cur_2d - p_last
                cur_2d = Vector((cur_2d.x, p_last.y)) if abs(d.x) >= abs(d.y) else Vector((p_last.x, cur_2d.y))
                self.snapped_pt = cur_2d
            for i in range(len(pts) - 1):
                self.preview_segs.append(line_seg(pts[i], pts[i + 1]))
            if (cur_2d - p_last).length > 1e-6:
                self.preview_segs.append(line_seg(p_last, cur_2d))
            context.area.header_text_set("LINEA: L=%.3fm%s%s | Enter: Confirmar | Der: Fin" % ((cur_2d - p_last).length, num_txt, stag))
        elif self.tool == 'CIRCLE_CENTER':
            r = (cur_2d - p0).length
            self.preview_segs = make_circle_segs(p0, r)
            context.area.header_text_set("CIRCULO: R=%.3fm (teclea radio + Enter)%s%s" % (r, num_txt, stag))
        elif self.tool == 'CIRCLE_2PT':
            r = 0.5 * (cur_2d - p0).length
            self.preview_segs = make_circle_segs(0.5 * (p0 + cur_2d), r)
            context.area.header_text_set("CIRCULO 2P: D=%.3fm%s%s" % (2 * r, num_txt, stag))
        elif self.tool == 'CIRCLE_3PT':
            if len(pts) == 1:
                self.preview_segs = [line_seg(p0, cur_2d)]
            else:
                cc = circumcircle_2d(p0, pts[1], cur_2d)
                self.preview_segs = make_circle_segs(cc[0], cc[1]) if cc else [line_seg(p0, pts[1]), line_seg(pts[1], cur_2d)]
            context.area.header_text_set("CIRCULO 3P%s" % stag)
        elif self.tool == 'ARC_3PT':
            self.preview_segs = [line_seg(p0, cur_2d)] if len(pts) == 1 else make_arc_3pt_segs(p0, pts[1], cur_2d)
            context.area.header_text_set("ARCO 3P%s" % stag)
        elif self.tool == 'ARC_CENTER':
            if len(pts) == 1:
                self.preview_segs = [line_seg(p0, cur_2d)]
            else:
                r = (pts[1] - p0).length
                a0, a1 = math.atan2(pts[1].y - p0.y, pts[1].x - p0.x), math.atan2(cur_2d.y - p0.y, cur_2d.x - p0.x)
                sweep = (a1 - a0) % (2 * math.pi)
                if shift_held:
                    sweep -= 2 * math.pi
                self.preview_segs = make_arc_segs(p0, r, a0, sweep)
            context.area.header_text_set("ARCO CENTRO%s" % stag)
        elif self.tool == 'ARC_TANGENT' and self.tan_dir is not None:
            self.preview_segs = make_tangent_arc_segs(p0, self.tan_dir, cur_2d)
            context.area.header_text_set("ARCO TANGENTE%s" % stag)
        elif self.tool == 'RECT_2PT':
            self.preview_segs = make_rect_segs(p0, cur_2d)
            context.area.header_text_set("RECT: %.3fx%.3f%s%s" % (abs(cur_2d.x - p0.x), abs(cur_2d.y - p0.y), num_txt, stag))
        elif self.tool == 'RECT_CENTER':
            d = cur_2d - p0
            self.preview_segs = make_rect_segs(p0 - d, p0 + d)
            context.area.header_text_set("RECT CENTRO: %.3fx%.3f%s%s" % (2 * abs(d.x), 2 * abs(d.y), num_txt, stag))
        elif self.tool == 'POLYGON':
            self.preview_segs = make_polygon_segs(p0, cur_2d, sc.cad_poly_sides)
            context.area.header_text_set("POLIGONO %d lados (Rueda cambia)%s%s" % (sc.cad_poly_sides, num_txt, stag))

    def _commit_shape(self, context, closed, label):
        if self.preview_segs:
            is_c = context.scene.cad_construction
            all_sp = read_sketch_splines(self.sketch_obj)
            all_sp.append((self.preview_segs, closed, is_c))
            welded = weld_open_splines(all_sp, tol=5e-4)
            write_sketch_splines(self.sketch_obj, welded)
            self.sketch_obj.cad_selected_part = len(welded) - 1 if welded else -1
            push_sketch_history(self.sketch_obj, label)
            self._refresh_cache(context)
        self.clicked_pts.clear()
        self.preview_segs, self.tan_dir, self.num_buf = [], None, ""

    def invoke(self, context, event):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        self.sketch_obj = context.scene.cad_sketch
        if len(self.sketch_obj.cad_history) == 0:
            push_sketch_history(self.sketch_obj, "Inicio")
        self.clicked_pts, self.preview_segs, self.pending_splines = [], [], []
        self.snapped_pt, self.snap_kind = None, None
        self.trim_info, self.fillet_info, self.tan_dir, self.num_buf = None, None, None, ""
        self._refresh_cache(context)
        self._handle = bpy.types.SpaceView3D.draw_handler_add(_draw_callback_3d, (self, context), 'WINDOW', 'POST_VIEW')
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _finish(self, context):
        if getattr(self, "_handle", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle, 'WINDOW')
            self._handle = None
        if context.area is not None:
            context.area.header_text_set(None)
            context.area.tag_redraw()
        return {'FINISHED'}

    def modal(self, context, event):
        wheel_tools = {'POLYGON', 'FILLET', 'OFFSET'}
        if event.type == 'MIDDLEMOUSE' or (event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and self.tool not in wheel_tools):
            return {'PASS_THROUGH'}
        if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and self.tool in wheel_tools:
            d = 1 if event.type == 'WHEELUPMOUSE' else -1
            sc = context.scene
            if self.tool == 'POLYGON':
                sc.cad_poly_sides = max(3, min(64, sc.cad_poly_sides + d))
            elif self.tool == 'FILLET':
                sc.cad_fillet_radius = max(0.002, sc.cad_fillet_radius + d * 0.01)
            elif self.tool == 'OFFSET':
                sc.cad_offset_dist += d * 0.01
            if self.snapped_pt is not None:
                self._build_preview(context, self.snapped_pt, event.shift)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'ESC':
            if self.num_buf:
                self.num_buf = ""
                if self.snapped_pt is not None:
                    self._build_preview(context, self.snapped_pt, event.shift)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            return self._finish(context)

        if event.value == 'PRESS' and self.clicked_pts and self.tool in {
            'LINE', 'CIRCLE_CENTER', 'CIRCLE_2PT', 'RECT_2PT', 'RECT_CENTER', 'POLYGON'
        }:
            if event.type in _NUM_KEY_MAP:
                ch = _NUM_KEY_MAP[event.type]
                if not (ch == '.' and '.' in self.num_buf):
                    self.num_buf += ch
                if self.snapped_pt is not None:
                    self._build_preview(context, self.snapped_pt, event.shift)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if event.type == 'BACK_SPACE':
                self.num_buf = self.num_buf[:-1]
                if self.snapped_pt is not None:
                    self._build_preview(context, self.snapped_pt, event.shift)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

        if event.type in {'RIGHTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            if event.type in {'RET', 'NUMPAD_ENTER'} and self.num_buf and self.clicked_pts and self.snapped_pt is not None:
                eff = self._effective_pt_from_num(self.snapped_pt)
                self._build_preview(context, eff, event.shift)
                if self.tool == 'LINE':
                    self.clicked_pts.append(eff)
                    self.num_buf = ""
                    self._build_preview(context, eff, event.shift)
                    context.area.tag_redraw()
                    return {'RUNNING_MODAL'}
                self._commit_shape(context, True, self.tool.title())
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if self.tool == 'LINE' and len(self.clicked_pts) >= 2:
                self.preview_segs = [line_seg(self.clicked_pts[i], self.clicked_pts[i + 1]) for i in range(len(self.clicked_pts) - 1)]
                self._commit_shape(context, False, "Polilinea")
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            return self._finish(context)

        if event.type == 'MOUSEMOVE':
            raw = raycast_sketch_plane(context, event, self.sketch_obj)
            if raw is not None:
                if self.tool in {'SELECT_PART', 'TRIM', 'FILLET', 'OFFSET', 'RECT_PAT'}:
                    self.snapped_pt, self.snap_kind = raw, None
                else:
                    self.snapped_pt, self.snap_kind = snap_point_magnetic(
                        raw, self.snap_items, self._snap_rad(context), context.scene.cad_snap_enabled
                    )
                self._build_preview(context, self.snapped_pt, event.shift)
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            raw = raycast_sketch_plane(context, event, self.sketch_obj)
            if raw is None:
                return {'RUNNING_MODAL'}
            if self.tool == 'SELECT_PART':
                sp_idx, _, _ = find_nearest_spline(self.spline_list, raw, self._snap_rad(context) * 2.0)
                if sp_idx is not None:
                    self.sketch_obj.cad_selected_part = sp_idx
                    return self._finish(context)
                return {'RUNNING_MODAL'}
            if self.tool == 'TRIM':
                info = find_trim_target(self.spline_list, self.per_hits, raw, self._snap_rad(context) * 1.5)
                if info is not None:
                    new_list = list(self.spline_list)
                    if info["mode"] == 'DELETE_WHOLE':
                        new_list.pop(info["sp_idx"])
                    else:
                        i_sp = info["sp_idx"]
                        new_list = new_list[:i_sp] + info["replacements"] + new_list[i_sp + 1:]
                    write_sketch_splines(self.sketch_obj, weld_open_splines(new_list, tol=5e-4))
                    push_sketch_history(self.sketch_obj, "Trim + Union")
                    self._refresh_cache(context)
                    self.preview_segs = []
                    context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if self.tool == 'FILLET':
                info = find_fillet_corner(self.spline_list, raw, context.scene.cad_fillet_radius, self._snap_rad(context) * 2.0)
                if info is not None:
                    nl = list(self.spline_list)
                    nl[info["sp_idx"]] = info["new_spline"]
                    write_sketch_splines(self.sketch_obj, nl)
                    push_sketch_history(self.sketch_obj, "Fillet R=%.3f" % context.scene.cad_fillet_radius)
                    self._refresh_cache(context)
                    self.preview_segs = []
                    context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if self.tool == 'OFFSET':
                self._build_preview(context, raw, event.shift)
                if self.pending_splines:
                    write_sketch_splines(self.sketch_obj, list(self.spline_list) + self.pending_splines)
                    push_sketch_history(self.sketch_obj, "Offset %.3f" % context.scene.cad_offset_dist)
                    self._refresh_cache(context)
                    self.preview_segs = []
                    context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if self.tool in {'CIRCULAR_PAT', 'RECT_PAT'}:
                pt, skind = snap_point_magnetic(raw, self.snap_items, self._snap_rad(context), context.scene.cad_snap_enabled)
                self.snapped_pt, self.snap_kind = pt, skind
                self._build_preview(context, pt, event.shift)
                if self.pending_splines:
                    write_sketch_splines(self.sketch_obj, weld_open_splines(list(self.spline_list) + self.pending_splines, tol=5e-4))
                    push_sketch_history(self.sketch_obj, "Patron Circular" if self.tool == 'CIRCULAR_PAT' else "Patron Rectangular")
                    self._refresh_cache(context)
                return self._finish(context)

            pt, skind = snap_point_magnetic(raw, self.snap_items, self._snap_rad(context), context.scene.cad_snap_enabled)
            self.snapped_pt, self.snap_kind = pt, skind
            if self.tool == 'MIRROR':
                self.clicked_pts.append(pt)
                if len(self.clicked_pts) == 2:
                    self._build_preview(context, pt, event.shift)
                    if self.pending_splines:
                        write_sketch_splines(self.sketch_obj, weld_open_splines(list(self.spline_list) + self.pending_splines, tol=5e-4))
                        push_sketch_history(self.sketch_obj, "Mirror")
                        self._refresh_cache(context)
                    return self._finish(context)
                return {'RUNNING_MODAL'}
            if self.tool == 'ARC_TANGENT':
                if not self.clicked_pts:
                    ep, td = self._find_open_endpoint_tangent(pt, self._snap_rad(context) * 2.0)
                    if ep is None:
                        return {'RUNNING_MODAL'}
                    self.clicked_pts.append(ep)
                    self.tan_dir = td
                    return {'RUNNING_MODAL'}
                self._build_preview(context, pt, event.shift)
                self._commit_shape(context, False, "Arco Tangente")
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if self.tool == 'LINE':
                rad = self._snap_rad(context)
                if self.clicked_pts and event.shift:
                    pl = self.clicked_pts[-1]
                    d = pt - pl
                    pt = Vector((pt.x, pl.y)) if abs(d.x) >= abs(d.y) else Vector((pl.x, pt.y))
                if len(self.clicked_pts) >= 3 and (pt - self.clicked_pts[0]).length <= rad:
                    self.clicked_pts.append(self.clicked_pts[0].copy())
                    self.preview_segs = [line_seg(self.clicked_pts[i], self.clicked_pts[i + 1]) for i in range(len(self.clicked_pts) - 1)]
                    self._commit_shape(context, True, "Polilinea Cerrada")
                else:
                    self.clicked_pts.append(pt)
                    self.num_buf = ""
                    self._build_preview(context, pt, event.shift)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

            pt_eff = self._effective_pt_from_num(pt) if self.clicked_pts else pt
            self.clicked_pts.append(pt_eff)
            need_3 = self.tool in {'CIRCLE_3PT', 'ARC_3PT', 'ARC_CENTER'}
            if (need_3 and len(self.clicked_pts) == 3) or (not need_3 and len(self.clicked_pts) == 2):
                self._build_preview(context, pt_eff, event.shift)
                self._commit_shape(context, self.tool not in {'ARC_3PT', 'ARC_CENTER'}, self.tool.title())
            else:
                self.num_buf = ""
                self._build_preview(context, pt_eff, event.shift)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        return {'RUNNING_MODAL'}


def _resolve_sketch_to_edit(context):
    ob = context.view_layer.objects.active
    if ob is not None:
        if ob.type == 'CURVE':
            return ob
        if ob.cad_source_sketch is not None and ob.cad_source_sketch.type == 'CURVE':
            return ob.cad_source_sketch
    sk = context.scene.cad_sketch
    if sk is not None and sk.type == 'CURVE':
        return sk
    return None


class CAD_OT_edit_sketch(bpy.types.Operator):
    bl_idname = "cad.edit_sketch"
    bl_label = "Editar Boceto"

    @classmethod
    def poll(cls, context):
        return _resolve_sketch_to_edit(context) is not None

    def execute(self, context):
        sk = _resolve_sketch_to_edit(context)
        if sk is None:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        sk.cad_is_sketch = True
        context.scene.cad_sketch = sk
        context.scene.cad_ui_tab = 'SKETCH'
        for o in context.selected_objects:
            o.select_set(False)
        sk.select_set(True)
        context.view_layer.objects.active = sk
        if len(sk.cad_history) == 0:
            push_sketch_history(sk, "Inicio")
        if context.scene.cad_auto_align_view:
            _align_view_to_sketch(context, sk)
        return {'FINISHED'}


class CAD_OT_toggle_edit_points(bpy.types.Operator):
    bl_idname = "cad.toggle_edit_points"
    bl_label = "Editar Puntos (Tab)"

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE'

    def execute(self, context):
        sk = context.scene.cad_sketch
        if context.mode == 'EDIT_CURVE':
            bpy.ops.object.mode_set(mode='OBJECT')
            push_sketch_history(sk, "Edicion manual puntos")
        else:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for o in context.selected_objects:
                o.select_set(False)
            sk.select_set(True)
            context.view_layer.objects.active = sk
            bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}


class CAD_OT_finish_sketch(bpy.types.Operator):
    bl_idname = "cad.finish_sketch"
    bl_label = "Terminar Boceto"

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        context.scene.cad_sketch = None
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class CAD_OT_circle_at_cursor(bpy.types.Operator):
    bl_idname = "cad.circle_at_cursor"
    bl_label = "Crear Circulo en Cursor 3D"
    bl_options = {'REGISTER', 'UNDO'}
    use_part_center: BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE'

    def execute(self, context):
        sc = context.scene
        sk = sc.cad_sketch
        if len(sk.cad_history) == 0:
            push_sketch_history(sk, "Inicio")
        splines = read_sketch_splines(sk)
        if self.use_part_center and 0 <= sk.cad_selected_part < len(splines):
            segs, cl, _ = splines[sk.cad_selected_part]
            c2d = spline_center_2d(segs, cl)
        else:
            c2d = world_to_sketch_2d(sk, sc.cursor.location)
        r = max(1e-4, sc.cad_quick_circle_r)
        splines.append((make_circle_segs(c2d, r), True, sc.cad_construction))
        write_sketch_splines(sk, splines)
        sk.cad_selected_part = len(splines) - 1
        push_sketch_history(sk, "Circulo Central R=%.3f" % r)
        return {'FINISHED'}


class CAD_OT_cursor_to_center(bpy.types.Operator):
    bl_idname = "cad.cursor_to_center"
    bl_label = "Cursor 3D al Centro"

    def execute(self, context):
        sc = context.scene
        sk = sc.cad_sketch
        if sk is not None and sk.type == 'CURVE':
            splines = read_sketch_splines(sk)
            if 0 <= sk.cad_selected_part < len(splines):
                segs, cl, _ = splines[sk.cad_selected_part]
                sc.cursor.location = sk.matrix_world @ v3(spline_center_2d(segs, cl))
                return {'FINISHED'}
            sc.cursor.location = sk.matrix_world.translation.copy()
        return {'FINISHED'}


class CAD_OT_select_part_idx(bpy.types.Operator):
    bl_idname = "cad.select_part_idx"
    bl_label = "Elegir Parte"
    index: IntProperty(default=-1)

    def execute(self, context):
        sk = context.scene.cad_sketch
        if sk is not None:
            sk.cad_selected_part = self.index
            if context.area:
                context.area.tag_redraw()
        return {'FINISHED'}


class CAD_OT_cycle_part(bpy.types.Operator):
    bl_idname = "cad.cycle_part"
    bl_label = "Cambiar Parte"
    step: IntProperty(default=1)

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE' and len(sk.data.splines) > 0

    def execute(self, context):
        sk = context.scene.cad_sketch
        n = len(sk.data.splines)
        cur = sk.cad_selected_part
        sk.cad_selected_part = (0 if self.step > 0 else n - 1) if cur < 0 else (cur + self.step) % n
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class CAD_OT_delete_selected_part(bpy.types.Operator):
    bl_idname = "cad.delete_selected_part"
    bl_label = "Eliminar Parte Seleccionada"

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE' and 0 <= sk.cad_selected_part < len(sk.data.splines)

    def execute(self, context):
        sk = context.scene.cad_sketch
        if len(sk.cad_history) == 0:
            push_sketch_history(sk, "Inicio")
        sp_list = read_sketch_splines(sk)
        idx = sk.cad_selected_part
        if 0 <= idx < len(sp_list):
            sp_list.pop(idx)
            write_sketch_splines(sk, sp_list)
            push_sketch_history(sk, "Eliminar Parte %d" % (idx + 1))
        return {'FINISHED'}


class CAD_OT_apply_circular_pattern_direct(bpy.types.Operator):
    bl_idname = "cad.apply_circular_pattern_direct"
    bl_label = "Aplicar Circular Pattern"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        sc = context.scene
        sk = sc.cad_sketch
        if sk is None or sk.type != 'CURVE' or len(sk.data.splines) == 0:
            return False
        if sc.cad_pat_center_mode == 'OBJECT' and sc.cad_pat_center_obj is None:
            return False
        return True

    def execute(self, context):
        sc = context.scene
        sk = sc.cad_sketch
        if len(sk.cad_history) == 0:
            push_sketch_history(sk, "Inicio")
        sp_list = read_sketch_splines(sk)
        mode = sc.cad_pat_center_mode
        if mode == 'CURSOR':
            c2d = world_to_sketch_2d(sk, sc.cursor.location)
        elif mode == 'OBJECT':
            c2d = get_object_center_2d_in_sketch(sk, sc.cad_pat_center_obj, sc.cad_pat_obj_center_type)
        elif mode == 'PART_CENTER':
            idx = sk.cad_selected_part if 0 <= sk.cad_selected_part < len(sp_list) else 0
            c2d = spline_center_2d(sp_list[idx][0], sp_list[idx][1])
        else:
            c2d = Vector((0.0, 0.0))

        out_sp, _ = compute_circular_pattern_splines(sc, sk, sp_list, c2d)
        if not out_sp:
            return {'CANCELLED'}
        write_sketch_splines(sk, weld_open_splines(sp_list + out_sp, tol=5e-4))
        push_sketch_history(sk, "Circular Pattern (%d)" % sc.cad_pat_qty)
        return {'FINISHED'}


class CAD_OT_apply_rect_pattern_direct(bpy.types.Operator):
    bl_idname = "cad.apply_rect_pattern_direct"
    bl_label = "Aplicar Rectangular Pattern"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE' and len(sk.data.splines) > 0

    def execute(self, context):
        sc = context.scene
        sk = sc.cad_sketch
        if len(sk.cad_history) == 0:
            push_sketch_history(sk, "Inicio")
        sp_list = read_sketch_splines(sk)
        out_sp, _ = compute_rect_pattern_splines(sc, sk, sp_list)
        if out_sp:
            write_sketch_splines(sk, weld_open_splines(sp_list + out_sp, tol=5e-4))
            push_sketch_history(sk, "Rectangular Pattern (%dx%d)" % (sc.cad_rect_q1, sc.cad_rect_q2))
        return {'FINISHED'}


class CAD_OT_boolean_2d(bpy.types.Operator):
    bl_idname = "cad.boolean_2d"
    bl_label = "Booleana 2D"

    mode: EnumProperty(
        items=[('UNION', "Unir Todas las Partes", ""), ('DIFF', "Restar Ultima", ""), ('INTERSECT', "Interseccion", "")],
        default='UNION',
    )

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE'

    def execute(self, context):
        sk = context.scene.cad_sketch
        if len(sk.cad_history) == 0:
            push_sketch_history(sk, "Inicio")
        try:
            res = boolean_2d_curves(read_sketch_splines(sk), self.mode)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        write_sketch_splines(sk, res)
        sk.cad_selected_part = 0 if res else -1
        lbl = {'UNION': "Unir Todas las Partes", 'DIFF': "Restar 2D", 'INTERSECT': "Interseccion 2D"}[self.mode]
        push_sketch_history(sk, lbl)
        return {'FINISHED'}


class CAD_OT_history_undo(bpy.types.Operator):
    bl_idname = "cad.history_undo"
    bl_label = "Deshacer"

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.cad_history_idx > 0

    def execute(self, context):
        restore_sketch_history(context.scene.cad_sketch, context.scene.cad_sketch.cad_history_idx - 1)
        return {'FINISHED'}


class CAD_OT_history_redo(bpy.types.Operator):
    bl_idname = "cad.history_redo"
    bl_label = "Rehacer"

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.cad_history_idx < len(sk.cad_history) - 1

    def execute(self, context):
        restore_sketch_history(context.scene.cad_sketch, context.scene.cad_sketch.cad_history_idx + 1)
        return {'FINISHED'}


class CAD_OT_history_jump(bpy.types.Operator):
    bl_idname = "cad.history_jump"
    bl_label = "Ir a paso"
    index: IntProperty()

    def execute(self, context):
        sk = context.scene.cad_sketch
        if sk is not None:
            restore_sketch_history(sk, self.index)
        return {'FINISHED'}


def _align_view_to_sketch(context, sk):
    if context.area and context.area.type == 'VIEW_3D' and context.region_data:
        rv3d = context.region_data
        rv3d.view_location = sk.matrix_world.translation.copy()
        rv3d.view_rotation = sk.matrix_world.to_quaternion()
        rv3d.view_perspective = 'ORTHO'


def _create_sketch_object(context, name, matrix_world, base_obj=None):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '2D'
    cu.fill_mode = 'NONE'
    cu.resolution_u = 48
    ob = bpy.data.objects.new(name, cu)
    ob.matrix_world = matrix_world
    ob.cad_is_sketch = True
    ob.cad_base_obj = base_obj
    ob.cad_selected_part = -1
    context.collection.objects.link(ob)
    for o in context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob
    context.scene.cad_sketch = ob
    push_sketch_history(ob, "Inicio Sketch")
    if context.scene.cad_auto_align_view:
        _align_view_to_sketch(context, ob)
    return ob


class CAD_OT_new_sketch_on_face(bpy.types.Operator):
    bl_idname = "cad.new_sketch_on_face"
    bl_label = "Sketch en Cara"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.view_layer.objects.active
        return ob is not None and ob.type == 'MESH' and context.mode == 'EDIT_MESH'

    def execute(self, context):
        ob = context.view_layer.objects.active
        bm = bmesh.from_edit_mesh(ob.data)
        sel = [f for f in bm.faces if f.select]
        if len(sel) != 1:
            self.report({'ERROR'}, "Selecciona exactamente 1 cara.")
            return {'CANCELLED'}
        f = sel[0]
        mw = ob.matrix_world
        origin = mw @ f.calc_center_median()
        z_ax = (mw.to_3x3().inverted().transposed() @ f.normal).normalized()
        best_e = max(f.edges, key=lambda e: ((mw @ e.verts[1].co) - (mw @ e.verts[0].co)).length)
        x_raw = (mw @ best_e.verts[1].co) - (mw @ best_e.verts[0].co)
        x_proj = x_raw - z_ax * x_raw.dot(z_ax)
        if x_proj.length < 1e-6:
            ref = Vector((1, 0, 0)) if abs(z_ax.x) < 0.9 else Vector((0, 1, 0))
            x_proj = z_ax.cross(ref)
        x_ax = x_proj.normalized()
        y_ax = z_ax.cross(x_ax).normalized()
        rot = Matrix((x_ax, y_ax, z_ax)).transposed().to_4x4()
        rot.translation = origin
        bpy.ops.object.mode_set(mode='OBJECT')
        _create_sketch_object(context, "Sketch_" + ob.name, rot, base_obj=ob)
        return {'FINISHED'}


class CAD_OT_new_sketch_plane(bpy.types.Operator):
    bl_idname = "cad.new_sketch_plane"
    bl_label = "Nuevo Sketch en Plano"
    bl_options = {'REGISTER', 'UNDO'}

    plane: EnumProperty(items=[('XY', "XY", ""), ('XZ', "XZ", ""), ('YZ', "YZ", "")], default='XY')
    at_cursor: BoolProperty(default=False)

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        mat = Matrix.Identity(4) if self.plane == 'XY' else (
            Matrix.Rotation(math.radians(90.0), 4, 'X') if self.plane == 'XZ'
            else Matrix.Rotation(math.radians(90.0), 4, 'Y')
        )
        if self.at_cursor:
            mat.translation = context.scene.cursor.location.copy()
        _create_sketch_object(context, "Sketch_" + self.plane, mat)
        return {'FINISHED'}


class CAD_OT_align_view_sketch(bpy.types.Operator):
    bl_idname = "cad.align_view_sketch"
    bl_label = "Vista Frontal"

    @classmethod
    def poll(cls, context):
        return context.area.type == 'VIEW_3D' and context.scene.cad_sketch is not None

    def execute(self, context):
        _align_view_to_sketch(context, context.scene.cad_sketch)
        return {'FINISHED'}


class CAD_OT_toggle_fill(bpy.types.Operator):
    bl_idname = "cad.toggle_fill"
    bl_label = "Relleno 2D"

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE'

    def execute(self, context):
        cu = context.scene.cad_sketch.data
        cu.fill_mode = 'NONE' if cu.fill_mode == 'BOTH' else 'BOTH'
        return {'FINISHED'}


class CAD_OT_weld_sketch(bpy.types.Operator):
    bl_idname = "cad.weld_sketch"
    bl_label = "Soldar Extremos"

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE'

    def execute(self, context):
        sk = context.scene.cad_sketch
        write_sketch_splines(sk, weld_open_splines(read_sketch_splines(sk), tol=5e-4))
        push_sketch_history(sk, "Soldar bordes")
        return {'FINISHED'}


class CAD_OT_extrude_to_mesh(bpy.types.Operator):
    bl_idname = "cad.extrude_to_mesh"
    bl_label = "Extruir Sketch a Malla Sólida"
    bl_options = {'REGISTER', 'UNDO'}

    depth: FloatProperty(name="Profundidad", default=0.25, min=-100.0, max=100.0, unit='LENGTH')

    @classmethod
    def poll(cls, context):
        sk = context.scene.cad_sketch
        return sk is not None and sk.type == 'CURVE' and len(sk.data.splines) > 0

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        sk = context.scene.cad_sketch
        normal_splines = [sp for sp in read_sketch_splines(sk) if not sp[2]]
        if not normal_splines:
            self.report({'ERROR'}, "No hay curvas normales en el Sketch.")
            return {'CANCELLED'}
        tmp_cu = bpy.data.curves.new("_tmp_sk", 'CURVE')
        tmp_cu.dimensions = '2D'
        tmp_cu.fill_mode = 'BOTH'
        tmp_cu.resolution_u = max(48, sk.data.resolution_u)
        tmp_ob = bpy.data.objects.new("_tmp_sk_ob", tmp_cu)
        tmp_ob.matrix_world = sk.matrix_world
        context.collection.objects.link(tmp_ob)
        write_sketch_splines(tmp_ob, normal_splines)

        depsgraph = context.evaluated_depsgraph_get()
        ob_eval = tmp_ob.evaluated_get(depsgraph)
        me_eval = ob_eval.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(me_eval)
        ob_eval.to_mesh_clear()
        bpy.data.objects.remove(tmp_ob, do_unlink=True)
        bpy.data.curves.remove(tmp_cu)

        if len(bm.faces) == 0:
            bm.free()
            self.report({'ERROR'}, "El Sketch necesita al menos 1 contorno cerrado.")
            return {'CANCELLED'}

        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(0.5), verts=bm.verts[:], edges=bm.edges[:])
        ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
        ext_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, verts=ext_v, vec=Vector((0.0, 0.0, self.depth)))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

        me_out = bpy.data.meshes.new(sk.name + "_Solid")
        bm.to_mesh(me_out)
        bm.free()
        out_ob = bpy.data.objects.new(sk.name + "_Solid", me_out)
        out_ob.matrix_world = sk.matrix_world
        out_ob.cad_source_sketch = sk
        context.collection.objects.link(out_ob)
        for o in context.selected_objects:
            o.select_set(False)
        out_ob.select_set(True)
        context.view_layer.objects.active = out_ob
        return {'FINISHED'}
         

class CAD_HistoryItem(bpy.types.PropertyGroup):
    label: StringProperty()
    payload: StringProperty()


def xloft_find_edge_components(edges):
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


def xloft_order_chain(edges):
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


def xloft_extract_chains_from_mesh_bm(bm, obj, edges):
    comps = xloft_find_edge_components(edges)
    chains = []
    active_elem = bm.select_history.active if hasattr(bm, "select_history") else None

    for comp in comps:
        verts, is_closed = xloft_order_chain(comp)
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


def xloft_extract_chains_from_curve_obj(context, obj, selected_only=False):
    data = obj.data
    flags = _get_constr_flags(obj)
    selected_spline_indices = None

    if selected_only:
        selected_spline_indices = set()
        for s_idx, sp in enumerate(data.splines):
            if s_idx < len(flags) and flags[s_idx]:
                continue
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
        if not any(flags):
            depsgraph = context.evaluated_depsgraph_get()
            eval_obj = obj.evaluated_get(depsgraph)
            temp_mesh = eval_obj.to_mesh()
            if temp_mesh is not None:
                bm = bmesh.new()
                bm.from_mesh(temp_mesh)
                eval_obj.to_mesh_clear()

                edges = [e for e in bm.edges if e.is_boundary] if len(bm.faces) > 0 else list(bm.edges)
                if edges:
                    comps = xloft_find_edge_components(edges)
                    chains = []
                    for s_idx, comp in enumerate(comps):
                        verts, is_closed = xloft_order_chain(comp)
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
        if s_idx < len(flags) and flags[s_idx]:
            continue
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


def xloft_extract_chains_from_selection(context):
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
            chains, err = xloft_extract_chains_from_mesh_bm(bm, obj, sel_edges)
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
            chains, err = xloft_extract_chains_from_curve_obj(context, obj, selected_only=True)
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
        valid_objs = [o for o in context.selected_objects if o.type in {'MESH', 'CURVE'} and not o.cad_is_loft_surface]
        if not valid_objs:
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
                chains, err = xloft_extract_chains_from_mesh_bm(bm, obj, edges)
                bm.free()
                if err:
                    return None, err
                all_chains.extend(chains)
            elif obj.type == 'CURVE':
                chains, err = xloft_extract_chains_from_curve_obj(context, obj, selected_only=False)
                if err:
                    return None, err
                if obj.cad_selected_part >= 0 and len(chains) > 1:
                    picked = [c for c in chains if c['spline_index'] == obj.cad_selected_part]
                    if picked:
                        chains = picked
                all_chains.extend(chains)

        if not all_chains:
            return None, "No valid edge chains or curves found."
        if len(all_chains) > 2:
            return None, f"Too many separate chains found ({len(all_chains)}). Max 2 at once."
        return all_chains, None

    return None, "Switch to Object Mode or Edit Mode."


def xloft_get_item_world_coords(context, item):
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
            chains, err = xloft_extract_chains_from_curve_obj(context, obj, selected_only=False)
            if not err and chains:
                for ch in chains:
                    if ch['spline_index'] == item.spline_index:
                        return ch['coords']
                if 0 <= item.spline_index < len(chains):
                    return chains[item.spline_index]['coords']

    raw = json.loads(item.coords_json)
    return [Vector(c) for c in raw]


def xloft_compute_arc_params(pts, is_closed=False):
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


def xloft_sample_pts(pts, params, t, is_closed=False):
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


def xloft_slice_polyline(pts, params, t_start, t_end):
    if t_end < t_start:
        t_start, t_end = t_end, t_start
    result = [xloft_sample_pts(pts, params, t_start, False)]
    for p, t in zip(pts, params):
        if t_start + 1e-5 < t < t_end - 1e-5:
            result.append(p.copy())
    result.append(xloft_sample_pts(pts, params, t_end, False))
    return result


def xloft_closest_u_and_dist(pts, params, query_pt, is_closed=False):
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


def xloft_rotate_closed_pair(pts, verts, idx):
    return pts[idx:] + pts[:idx], verts[idx:] + verts[:idx]


def xloft_reverse_closed_pair(pts, verts):
    return [pts[0]] + list(reversed(pts[1:])), [verts[0]] + list(reversed(verts[1:]))


def xloft_should_reverse_by_quarters(pts_a, closed_a, pts_b, closed_b):
    ta = xloft_compute_arc_params(pts_a, closed_a)
    tb = xloft_compute_arc_params(pts_b, closed_b)
    pa_25 = xloft_sample_pts(pts_a, ta, 0.25, closed_a)
    pa_75 = xloft_sample_pts(pts_a, ta, 0.75, closed_a)
    pb_25 = xloft_sample_pts(pts_b, tb, 0.25, closed_b)
    pb_75 = xloft_sample_pts(pts_b, tb, 0.75, closed_b)
    d_same = (pa_25 - pb_25).length + (pa_75 - pb_75).length
    d_rev = (pa_25 - pb_75).length + (pa_75 - pb_25).length
    return d_rev < d_same


def xloft_align_pair_for_segment(pts_a, verts_a, closed_a, pts_b, verts_b, closed_b):
    pa, va = list(pts_a), list(verts_a)
    pb, vb = list(pts_b), list(verts_b)

    if closed_a and closed_b:
        best_idx = min(range(len(pb)), key=lambda idx: (pb[idx] - pa[0]).length_squared)
        pb, vb = xloft_rotate_closed_pair(pb, vb, best_idx)
        if xloft_should_reverse_by_quarters(pa, True, pb, True):
            pb, vb = xloft_reverse_closed_pair(pb, vb)
    elif closed_a and not closed_b:
        gap_mid = (pb[0] + pb[-1]) * 0.5
        best_idx = min(range(len(pa)), key=lambda idx: (pa[idx] - gap_mid).length_squared)
        pa, va = xloft_rotate_closed_pair(pa, va, best_idx)
        if xloft_should_reverse_by_quarters(pa, True, pb, False):
            pa, va = xloft_reverse_closed_pair(pa, va)
    elif not closed_a and closed_b:
        gap_mid = (pa[0] + pa[-1]) * 0.5
        best_idx = min(range(len(pb)), key=lambda idx: (pb[idx] - gap_mid).length_squared)
        pb, vb = xloft_rotate_closed_pair(pb, vb, best_idx)
        if xloft_should_reverse_by_quarters(pa, False, pb, True):
            pb, vb = xloft_reverse_closed_pair(pb, vb)
    else:
        d_same = (pa[0] - pb[0]).length + (pa[-1] - pb[-1]).length
        d_rev = (pa[0] - pb[-1]).length + (pa[-1] - pb[0]).length
        if d_rev < d_same:
            pb.reverse()
            vb.reverse()

    return pa, va, pb, vb


def xloft_smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def xloft_eval_multi_rail_offset(rail_entries, u, v, is_closed_seg):
    if not rail_entries:
        return Vector((0.0, 0.0, 0.0))

    samples = []
    for r in rail_entries:
        r_pts = r['pts']
        r_params = r['params']
        r_pos = xloft_sample_pts(r_pts, r_params, v, False)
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
                t = xloft_smoothstep(t)
            return d0.lerp(d1, t)

    return Vector((0.0, 0.0, 0.0))


def xloft_stitch_rows(bm, row1, t1, row2, t2):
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


def xloft_renumber(collection, prefix):
    for idx, item in enumerate(collection):
        item.name = f"{prefix}{idx + 1}"


class XLOFT_ProfileItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="P1")
    obj_name: StringProperty(name="Object", default="")
    obj_type: StringProperty(name="Type", default="MESH")
    spline_index: IntProperty(name="Spline Index", default=0)
    vert_indices_str: StringProperty(name="Indices", default="")
    coords_json: StringProperty(name="Coords", default="[]")
    is_closed: BoolProperty(name="Closed", default=False)
    vert_count: IntProperty(name="Verts", default=0)


class XLOFT_RailItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", default="R1")
    obj_name: StringProperty(name="Object", default="")
    obj_type: StringProperty(name="Type", default="MESH")
    spline_index: IntProperty(name="Spline Index", default=0)
    vert_indices_str: StringProperty(name="Indices", default="")
    coords_json: StringProperty(name="Coords", default="[]")
    is_closed: BoolProperty(name="Closed", default=False)
    vert_count: IntProperty(name="Verts", default=0)
    profile_a: IntProperty(name="P1", default=1, min=1)
    profile_b: IntProperty(name="P2", default=2, min=1)


class XLOFT_UL_profiles(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            ico = 'OUTLINER_OB_CURVE' if item.obj_type == 'CURVE' else 'EDGESEL'
            row.label(text=item.name, icon=ico)
            row.label(text=item.obj_name)
            row.label(text=f"{item.vert_count} v")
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


class XLOFT_OT_add_profile(bpy.types.Operator):
    bl_idname = "xloft.add_profile"
    bl_label = "Add Profile"
    bl_description = "Store 1 or 2 selected Mesh/Curve chains as Profiles (non-active = 1st, active = 2nd)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        chains, err = xloft_extract_chains_from_selection(context)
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

        xloft_renumber(profiles, "P")
        context.scene.xloft_profiles_index = len(profiles) - 1
        return {'FINISHED'}


class XLOFT_OT_delete_profile(bpy.types.Operator):
    bl_idname = "xloft.delete_profile"
    bl_label = "Delete Profile"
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
            xloft_renumber(profiles, "P")
            scene.xloft_profiles_index = min(max(0, idx - 1), max(0, len(profiles) - 1))
        return {'FINISHED'}


class XLOFT_OT_move_profile(bpy.types.Operator):
    bl_idname = "xloft.move_profile"
    bl_label = "Move Profile"
    bl_options = {'REGISTER', 'UNDO'}

    direction: EnumProperty(items=[('UP', "Up", ""), ('DOWN', "Down", "")])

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
            xloft_renumber(profiles, "P")
            scene.xloft_profiles_index = new_idx
        return {'FINISHED'}


class XLOFT_OT_clear_profiles(bpy.types.Operator):
    bl_idname = "xloft.clear_profiles"
    bl_label = "Clear Profiles"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_profiles) > 0

    def execute(self, context):
        context.scene.xloft_profiles.clear()
        context.scene.xloft_profiles_index = 0
        return {'FINISHED'}


class XLOFT_OT_add_rail(bpy.types.Operator):
    bl_idname = "xloft.add_rail"
    bl_label = "Add Rail"
    bl_description = "Store 1 or 2 selected Mesh/Curve chains as Rails (non-active = 1st, active = 2nd)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        chains, err = xloft_extract_chains_from_selection(context)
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
                p_pts = xloft_get_item_world_coords(context, p_item)
                p_params = xloft_compute_arc_params(p_pts, p_item.is_closed)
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
                best_a = min(range(len(p_data)), key=lambda i: xloft_closest_u_and_dist(*p_data[i][:2], coords[0], p_data[i][2])[1])
                best_b = min(range(len(p_data)), key=lambda i: xloft_closest_u_and_dist(*p_data[i][:2], coords[-1], p_data[i][2])[1])
                if best_a != best_b:
                    item.profile_a = min(best_a, best_b) + 1
                    item.profile_b = max(best_a, best_b) + 1
                else:
                    item.profile_a = max(1, len(profiles) - 1)
                    item.profile_b = len(profiles)
            else:
                item.profile_a = 1
                item.profile_b = 2

        xloft_renumber(rails, "R")
        scene.xloft_rails_index = len(rails) - 1
        return {'FINISHED'}


class XLOFT_OT_delete_rail(bpy.types.Operator):
    bl_idname = "xloft.delete_rail"
    bl_label = "Delete Rail"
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
            xloft_renumber(rails, "R")
            scene.xloft_rails_index = min(max(0, idx - 1), max(0, len(rails) - 1))
        return {'FINISHED'}


class XLOFT_OT_clear_rails(bpy.types.Operator):
    bl_idname = "xloft.clear_rails"
    bl_label = "Clear Rails"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.xloft_rails) > 0

    def execute(self, context):
        context.scene.xloft_rails.clear()
        context.scene.xloft_rails_index = 0
        return {'FINISHED'}


class XLOFT_OT_generate_surface(bpy.types.Operator):
    bl_idname = "xloft.generate_surface"
    bl_label = "Generate Surface"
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

        raw_pts_list = []
        closed_flags = []
        for p_item in profiles:
            pts = xloft_get_item_world_coords(context, p_item)
            if len(pts) < 2:
                self.report({'WARNING'}, f"{p_item.name} has fewer than 2 vertices.")
                return {'CANCELLED'}
            raw_pts_list.append(pts)
            closed_flags.append(p_item.is_closed)

        bm = bmesh.new()
        profile_bmverts = [[bm.verts.new(co) for co in pts] for pts in raw_pts_list]

        seg_data = []
        for seg_idx in range(n_profiles - 1):
            if seg_idx == 0:
                base_pts_a = raw_pts_list[0]
                base_verts_a = profile_bmverts[0]
            else:
                base_pts_a = seg_data[-1]['pts_b']
                base_verts_a = seg_data[-1]['verts_b']

            ca = closed_flags[seg_idx]
            cb = closed_flags[seg_idx + 1]
            pa, va, pb, vb = xloft_align_pair_for_segment(
                base_pts_a, base_verts_a, ca,
                raw_pts_list[seg_idx + 1], profile_bmverts[seg_idx + 1], cb,
            )
            seg_data.append({
                'pts_a': pa,
                'verts_a': va,
                'closed_a': ca,
                't_a': xloft_compute_arc_params(pa, ca),
                'pts_b': pb,
                'verts_b': vb,
                'closed_b': cb,
                't_b': xloft_compute_arc_params(pb, cb),
                'is_closed_seg': ca and cb,
            })

        segment_rails = [[] for _ in range(n_profiles - 1)]

        for r_item in rails:
            pa = r_item.profile_a
            pb = r_item.profile_b
            if pa == pb or pa < 1 or pb < 1 or pa > n_profiles or pb > n_profiles:
                self.report({'WARNING'}, f"{r_item.name} has invalid profile targets (P{pa} - P{pb}). Skipped.")
                continue

            idx_a = min(pa, pb) - 1
            idx_b = max(pa, pb) - 1

            r_pts = xloft_get_item_world_coords(context, r_item)
            if len(r_pts) < 2:
                continue

            start_seg = seg_data[idx_a]
            end_seg = seg_data[idx_b - 1]

            d_same = (
                xloft_closest_u_and_dist(start_seg['pts_a'], start_seg['t_a'], r_pts[0], start_seg['closed_a'])[1]
                + xloft_closest_u_and_dist(end_seg['pts_b'], end_seg['t_b'], r_pts[-1], end_seg['closed_b'])[1]
            )
            d_rev = (
                xloft_closest_u_and_dist(start_seg['pts_a'], start_seg['t_a'], r_pts[-1], start_seg['closed_a'])[1]
                + xloft_closest_u_and_dist(end_seg['pts_b'], end_seg['t_b'], r_pts[0], end_seg['closed_b'])[1]
            )
            if d_rev < d_same:
                r_pts = list(reversed(r_pts))

            r_params = xloft_compute_arc_params(r_pts, False)

            if idx_b - idx_a == 1:
                u_a, _ = xloft_closest_u_and_dist(start_seg['pts_a'], start_seg['t_a'], r_pts[0], start_seg['closed_a'])
                u_b, _ = xloft_closest_u_and_dist(start_seg['pts_b'], start_seg['t_b'], r_pts[-1], start_seg['closed_b'])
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
                        pt_cand = xloft_sample_pts(r_pts, r_params, t_cand, False)
                        _, d_cand = xloft_closest_u_and_dist(mid_seg['pts_a'], mid_seg['t_a'], pt_cand, mid_seg['closed_a'])
                        if d_cand < best_d:
                            best_d = d_cand
                            best_t = t_cand
                    split_t.append(max(split_t[-1] + 1e-4, min(0.999, best_t)))
                split_t.append(1.0)

                for seg_offset in range(idx_b - idx_a):
                    seg_idx = idx_a + seg_offset
                    cur_seg = seg_data[seg_idx]
                    sub_pts = xloft_slice_polyline(r_pts, r_params, split_t[seg_offset], split_t[seg_offset + 1])
                    sub_params = xloft_compute_arc_params(sub_pts, False)
                    u_a, _ = xloft_closest_u_and_dist(cur_seg['pts_a'], cur_seg['t_a'], sub_pts[0], cur_seg['closed_a'])
                    u_b, _ = xloft_closest_u_and_dist(cur_seg['pts_b'], cur_seg['t_b'], sub_pts[-1], cur_seg['closed_b'])
                    segment_rails[seg_idx].append({
                        'pts': sub_pts,
                        'params': sub_params,
                        'u_a': u_a,
                        'u_b': u_b,
                    })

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
                    pa = xloft_sample_pts(pts_a, t_a, u, closed_a)
                    pb = xloft_sample_pts(pts_b, t_b, u, closed_b)
                    base_pos = pa.lerp(pb, v_param)
                    offset = xloft_eval_multi_rail_offset(rails_here, u, v_param, is_closed_seg)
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
                created_faces.extend(xloft_stitch_rows(bm, row_a_wrapped, t_a, row_b_wrapped, t_b))
            else:
                first_row = grid_rows[0] + ([grid_rows[0][0]] if is_closed_seg else [])
                created_faces.extend(xloft_stitch_rows(bm, row_a_wrapped, t_a, first_row, t_grid))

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
                created_faces.extend(xloft_stitch_rows(bm, last_row, t_grid, row_b_wrapped, t_b))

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

        for f in bm.faces:
            f.smooth = True

        new_mesh = bpy.data.meshes.new("Loft_Surface")
        bm.to_mesh(new_mesh)
        bm.free()

        new_obj = bpy.data.objects.new("Loft_Surface", new_mesh)
        new_obj.cad_is_loft_surface = True
        context.collection.objects.link(new_obj)

        if context.mode == 'OBJECT':
            bpy.ops.object.select_all(action='DESELECT')
            new_obj.select_set(True)
            context.view_layer.objects.active = new_obj

        return {'FINISHED'}


class PolyCurve3D:
    def __init__(self, pts, closed, sharp_angle_deg=35.0):
        cleaned = []
        for p in pts:
            if not cleaned or (p - cleaned[-1]).length > 1e-9:
                cleaned.append(p.copy())
        if closed and len(cleaned) >= 2 and (cleaned[-1] - cleaned[0]).length <= 1e-9:
            cleaned.pop()
        if len(cleaned) < 2:
            raise ValueError("La curva necesita al menos 2 vertices.")
        self.p, self.closed = cleaned, closed
        n = len(cleaned)
        segs = n if closed else n - 1
        self.seg = [(cleaned[(i + 1) % n] - cleaned[i]).length for i in range(segs)]
        self.cum = [0.0]
        for l in self.seg:
            self.cum.append(self.cum[-1] + l)
        self.L = self.cum[-1]
        if self.L <= 1e-12:
            raise ValueError("Curva de longitud cero.")

        sharp_rad = math.radians(sharp_angle_deg)
        self.m_out = [Vector((0, 0, 0)) for _ in range(segs)]
        self.m_in = [Vector((0, 0, 0)) for _ in range(segs)]
        slopes = [(cleaned[(i + 1) % n] - cleaned[i]) / max(1e-12, self.seg[i]) for i in range(segs)]

        if n == 2 and not closed:
            self.m_out[0] = slopes[0]
            self.m_in[0] = slopes[0]
            return

        v_in = [Vector((0, 0, 0)) for _ in range(n)]
        v_out = [Vector((0, 0, 0)) for _ in range(n)]
        for i in range(n):
            if not closed and i == 0:
                v_out[0] = slopes[0]
                continue
            if not closed and i == n - 1:
                v_in[-1] = slopes[-1]
                continue
            i_prev = (i - 1) % segs
            i_next = i % segs
            s0, s1 = slopes[i_prev], slopes[i_next]
            ang = s0.angle(s1, 0.0) if (s0.length > 1e-9 and s1.length > 1e-9) else 0.0
            if ang > sharp_rad:
                v_in[i] = s0
                v_out[i] = s1
            else:
                h0, h1 = max(1e-12, self.seg[i_prev]), max(1e-12, self.seg[i_next])
                bes = (h1 * s0 + h0 * s1) / (h0 + h1)
                v_in[i] = bes
                v_out[i] = bes

        if not closed and n >= 3:
            if slopes[0].angle(slopes[1], 0.0) <= sharp_rad:
                v_out[0] = 1.5 * slopes[0] - 0.5 * v_in[1]
            if slopes[-2].angle(slopes[-1], 0.0) <= sharp_rad:
                v_in[-1] = 1.5 * slopes[-1] - 0.5 * v_out[-2]

        for i in range(segs):
            self.m_out[i] = v_out[i]
            self.m_in[i] = v_in[(i + 1) % n]

    def eval(self, s):
        s = (s % self.L) if self.closed else max(0.0, min(self.L, s))
        n = len(self.p)
        i = min(max(0, bisect.bisect_right(self.cum, s) - 1), len(self.seg) - 1)
        h = self.seg[i]
        if h <= 1e-12:
            return self.p[i].copy()
        t = (s - self.cum[i]) / h
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * self.p[i] + (t3 - 2 * t2 + t) * (h * self.m_out[i])
                + (-2 * t3 + 3 * t2) * self.p[(i + 1) % n] + (t3 - t2) * (h * self.m_in[i]))


def chain_from_object(context, obj):
    if obj is None:
        raise ValueError("Objeto nulo.")
    if obj.type == 'CURVE':
        chains, err = xloft_extract_chains_from_curve_obj(context, obj, selected_only=False)
        if err:
            raise ValueError(err)
        if obj.cad_selected_part >= 0 and len(chains) > 1:
            picked = [c for c in chains if c['spline_index'] == obj.cad_selected_part]
            if picked:
                return picked[0]['coords'], picked[0]['is_closed']
        if len(chains) != 1:
            raise ValueError("'%s' debe tener 1 spline activo (o elige una parte)." % obj.name)
        return chains[0]['coords'], chains[0]['is_closed']
    if obj.type == 'MESH':
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        edges = [e for e in bm.edges if e.is_boundary] if len(bm.faces) > 0 else list(bm.edges)
        if not edges:
            bm.free()
            raise ValueError("'%s' no tiene bordes validos." % obj.name)
        chains, err = xloft_extract_chains_from_mesh_bm(bm, obj, edges)
        bm.free()
        if err or len(chains) != 1:
            raise ValueError(err or "Debe tener 1 sola cadena.")
        return chains[0]['coords'], chains[0]['is_closed']
    raise ValueError("Debe ser Mesh o Curve.")


def _mesh_from_grid(context, verts, nu, nv, wrap, name):
    faces = []
    for j in range(nv - 1):
        for i in range(nu if wrap else nu - 1):
            i2 = (i + 1) % nu
            faces.append((j * nu + i, j * nu + i2, (j + 1) * nu + i2, (j + 1) * nu + i))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    context.collection.objects.link(ob)
    for o in context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob
    return ob


class CAD_OT_surface_extrude(bpy.types.Operator):
    bl_idname = "cad.surface_extrude"
    bl_label = "Surface Extrude"
    bl_options = {'REGISTER', 'UNDO'}
    distance: FloatProperty(name="Distance", default=0.5, min=-50.0, max=50.0, unit='LENGTH')

    @classmethod
    def poll(cls, context):
        ob = context.view_layer.objects.active
        return ob is not None and ob.type in {'MESH', 'CURVE'}

    def execute(self, context):
        ob = context.view_layer.objects.active
        try:
            pts, closed = chain_from_object(context, ob)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        pc = PolyCurve3D(pts, closed, context.scene.cad_surf_sharp_deg)
        nu, nv = context.scene.cad_surf_res_u, context.scene.cad_surf_res_v
        dir_z = (ob.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        sec = [pc.eval(pc.L * i / nu if closed else pc.L * i / (nu - 1)) for i in range(nu)]
        verts = [p + dir_z * (self.distance * j / (nv - 1)) for j in range(nv) for p in sec]
        _mesh_from_grid(context, verts, nu, nv, closed, "SurfaceExtrude")
        return {'FINISHED'}


class CAD_OT_surface_revolve(bpy.types.Operator):
    bl_idname = "cad.surface_revolve"
    bl_label = "Surface Revolve"
    bl_options = {'REGISTER', 'UNDO'}
    axis: EnumProperty(items=[('Z', "Z", ""), ('X', "X", ""), ('Y', "Y", "")], default='Z')
    angle_deg: FloatProperty(name="Angle", default=360.0, min=1.0, max=360.0)

    @classmethod
    def poll(cls, context):
        ob = context.view_layer.objects.active
        return ob is not None and ob.type in {'MESH', 'CURVE'}

    def execute(self, context):
        ob = context.view_layer.objects.active
        try:
            pts, closed = chain_from_object(context, ob)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        pc = PolyCurve3D(pts, closed, context.scene.cad_surf_sharp_deg)
        nu, nv = context.scene.cad_surf_res_u, context.scene.cad_surf_res_v
        sec = [pc.eval(pc.L * i / nu if closed else pc.L * i / (nu - 1)) for i in range(nu)]
        full = abs(self.angle_deg - 360.0) < 1e-3
        rad = math.radians(self.angle_deg)
        verts = [Matrix.Rotation(rad * (j / nv if full else j / (nv - 1)), 3, self.axis) @ p
                 for j in range(nv) for p in sec]
        faces = [
            (j * nu + i, j * nu + (i + 1) % nu, ((j + 1) % nv) * nu + (i + 1) % nu, ((j + 1) % nv) * nu + i)
            for j in range(nv if full else nv - 1)
            for i in range(nu if closed else nu - 1)
        ]
        me = bpy.data.meshes.new("SurfaceRevolve")
        me.from_pydata([tuple(v) for v in verts], [], faces)
        me.update()
        for p in me.polygons:
            p.use_smooth = True
        out = bpy.data.objects.new("SurfaceRevolve", me)
        context.collection.objects.link(out)
        for o in context.selected_objects:
            o.select_set(False)
        out.select_set(True)
        context.view_layer.objects.active = out
        return {'FINISHED'}


class CAD_OT_surface_sweep(bpy.types.Operator):
    bl_idname = "cad.surface_sweep"
    bl_label = "Surface Sweep (Profile + Path)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len([o for o in context.selected_objects if o.type in {'MESH', 'CURVE'}]) == 2

    def execute(self, context):
        act = context.view_layer.objects.active
        sel = [o for o in context.selected_objects if o.type in {'MESH', 'CURVE'}]
        prof_ob, path_ob = (sel[0] if sel[1] == act else sel[1]), act
        try:
            p_pts, p_cl = chain_from_object(context, prof_ob)
            r_pts, r_cl = chain_from_object(context, path_ob)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        prof = PolyCurve3D(p_pts, p_cl, context.scene.cad_surf_sharp_deg)
        path = PolyCurve3D(r_pts, r_cl, context.scene.cad_surf_sharp_deg)
        nu, nv = context.scene.cad_surf_res_u, context.scene.cad_surf_res_v
        sec = [prof.eval(prof.L * i / nu if p_cl else prof.L * i / (nu - 1)) for i in range(nu)]
        p0 = path.eval(0.0)
        t0 = (path.eval(1e-3 * path.L) - p0).normalized()
        up = Vector((0, 0, 1)) if abs(t0.z) < 0.9 else Vector((1, 0, 0))
        x0 = up.cross(t0).normalized()
        m0_inv = Matrix((x0, t0.cross(x0).normalized(), t0)).transposed().inverted()
        local_sec = [m0_inv @ (p - p0) for p in sec]
        verts = []
        for j in range(nv):
            s = path.L * (j / (nv - 1))
            pj = path.eval(s)
            tj = (path.eval(min(path.L, s + 1e-3 * path.L)) - path.eval(max(0.0, s - 1e-3 * path.L))).normalized()
            up_j = Vector((0, 0, 1)) if abs(tj.z) < 0.9 else Vector((1, 0, 0))
            xj = up_j.cross(tj).normalized()
            mj = Matrix((xj, tj.cross(xj).normalized(), tj)).transposed()
            for lp in local_sec:
                verts.append(pj + mj @ lp)
        _mesh_from_grid(context, verts, nu, nv, p_cl, "SurfaceSweep")
        return {'FINISHED'}


class CAD_OT_surface_patch(bpy.types.Operator):
    bl_idname = "cad.surface_patch"
    bl_label = "Patch (Smooth Fill)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.view_layer.objects.active
        return ob is not None and ob.type in {'MESH', 'CURVE'}

    def execute(self, context):
        ob = context.view_layer.objects.active
        try:
            pts, _ = chain_from_object(context, ob)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        loop = PolyCurve3D(pts, True, context.scene.cad_surf_sharp_deg)
        L = loop.L
        nu, nv = context.scene.cad_surf_res_u, context.scene.cad_surf_res_v
        B = [loop.eval(0.25 * L * i / (nu - 1)) for i in range(nu)]
        R = [loop.eval(0.25 * L + 0.25 * L * j / (nv - 1)) for j in range(nv)]
        T = [loop.eval(0.75 * L - 0.25 * L * i / (nu - 1)) for i in range(nu)]
        Lf = [loop.eval(L - 0.25 * L * j / (nv - 1)) for j in range(nv)]
        P0, P1, P2, P3 = B[0], B[-1], T[-1], T[0]
        verts = [
            (1 - j / (nv - 1)) * B[i] + (j / (nv - 1)) * T[i]
            + (1 - i / (nu - 1)) * Lf[j] + (i / (nu - 1)) * R[j]
            - ((1 - i / (nu - 1)) * (1 - j / (nv - 1)) * P0
               + (i / (nu - 1)) * (1 - j / (nv - 1)) * P1
               + (i / (nu - 1)) * (j / (nv - 1)) * P2
               + (1 - i / (nu - 1)) * (j / (nv - 1)) * P3)
            for j in range(nv) for i in range(nu)
        ]
        _mesh_from_grid(context, verts, nu, nv, False, "PatchSurface")
        return {'FINISHED'}


class CAD_OT_surface_offset(bpy.types.Operator):
    bl_idname = "cad.surface_offset"
    bl_label = "Offset Surface"
    bl_options = {'REGISTER', 'UNDO'}
    distance: FloatProperty(name="Distance", default=0.1, min=-50.0, max=50.0, unit='LENGTH')

    @classmethod
    def poll(cls, context):
        ob = context.view_layer.objects.active
        return ob is not None and ob.type == 'MESH' and len(ob.data.polygons) > 0

    def execute(self, context):
        ob = context.view_layer.objects.active
        me = ob.data.copy()
        for v in me.vertices:
            v.co = v.co + v.normal * self.distance
        me.update()
        out = bpy.data.objects.new(ob.name + "_Offset", me)
        out.matrix_world = ob.matrix_world
        context.collection.objects.link(out)
        for o in context.selected_objects:
            o.select_set(False)
        out.select_set(True)
        context.view_layer.objects.active = out
        return {'FINISHED'}


class CAD_UL_sketch_history(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        ic = 'RADIOBUT_ON' if index == data.cad_history_idx else 'RADIOBUT_OFF'
        row.operator("cad.history_jump", text="%d. %s" % (index, item.label), icon=ic, emboss=False).index = index


class CAD_PT_main_suite(bpy.types.Panel):
    bl_label = "CAD Facil + Superficies"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CAD Suite"

    def draw(self, context):
        layout = self.layout
        sc = context.scene
        layout.prop(sc, "cad_ui_tab", expand=True)
        if sc.cad_ui_tab == 'SKETCH':
            self._draw_sketch(context, layout, sc)
        else:
            self._draw_surface(context, layout, sc)

    def _draw_sketch(self, context, layout, sc):
        sk = sc.cad_sketch
        act = context.view_layer.objects.active

        b1 = layout.box()
        r_new = b1.row(align=True)
        r_new.operator("cad.new_sketch_on_face", text="En Cara", icon='FACESEL')
        op_cur = r_new.operator("cad.new_sketch_plane", text="En Cursor 3D", icon='CURSOR')
        op_cur.plane = 'XY'
        op_cur.at_cursor = True

        r_pl = b1.row(align=True)
        for pl in ('XY', 'XZ', 'YZ'):
            op = r_pl.operator("cad.new_sketch_plane", text=pl)
            op.plane = pl
            op.at_cursor = False
        r_pl.prop(sc, "cad_auto_align_view", text="AutoVista", toggle=True)

        b1.prop(sc, "cad_sketch", text="Boceto")

        cand_sk = _resolve_sketch_to_edit(context)
        if cand_sk is not None and (sk is None or cand_sk != sk or act != sk):
            b1.operator("cad.edit_sketch", text="Editar Boceto: %s" % cand_sk.name, icon='GREASEPENCIL')

        if sk is not None and sk.type == 'CURVE':
            r_ed = b1.row(align=True)
            if context.mode == 'EDIT_CURVE':
                r_ed.operator("cad.toggle_edit_points", text="Volver a Boceto CAD", icon='CHECKMARK', depress=True)
            else:
                r_ed.operator("cad.edit_sketch", text="Editar Boceto", icon='GREASEPENCIL')
                r_ed.operator("cad.toggle_edit_points", text="Puntos", icon='EDITMODE_HLT')
            r_ed.operator("cad.align_view_sketch", text="", icon='VIEW_ORTHO')
            r_ed.operator("cad.toggle_fill", text="", icon='SHADING_SOLID', depress=(sk.data.fill_mode == 'BOTH'))
            r_ed.operator("cad.finish_sketch", text="", icon='X')

        if sk is None or sk.type != 'CURVE':
            b1.label(text="Elige un Boceto o crea uno nuevo arriba.", icon='INFO')
            return

        if context.mode == 'EDIT_CURVE':
            bw = layout.box()
            bw.label(text="Editando puntos Bezier (Edit Mode).", icon='INFO')
            bw.operator("cad.toggle_edit_points", text="Volver a Dibujar CAD", icon='CHECKMARK')
            return

        bh = layout.box()
        rh = bh.row(align=True)
        rh.operator("cad.history_undo", text="Deshacer", icon='LOOP_BACK')
        rh.operator("cad.history_redo", text="Rehacer", icon='LOOP_FORWARDS')
        rh.prop(sc, "cad_show_hist_list", text="%d" % len(sk.cad_history), icon='TIME', toggle=True)
        if sc.cad_show_hist_list:
            bh.template_list("CAD_UL_sketch_history", "", sk, "cad_history", sk, "cad_history_idx", rows=3)

        bsn = layout.box()
        rs = bsn.row(align=True)
        rs.prop(sc, "cad_snap_enabled", text="Iman (Cursor3D/Centros)", icon='SNAP_ON', toggle=True)
        rs.prop(sc, "cad_snap_strength", text="Fuerza")

        rq = bsn.row(align=True)
        rq.operator("cad.circle_at_cursor", text="Circulo en Cursor 3D", icon='MESH_CIRCLE').use_part_center = False
        rq.prop(sc, "cad_quick_circle_r", text="R")
        rq2 = bsn.row(align=True)
        rq2.operator("cad.circle_at_cursor", text="Circulo en Centro Parte", icon='PIVOT_MEDIAN').use_part_center = True
        rq2.operator("cad.cursor_to_center", text="Cursor->Centro", icon='CURSOR')

        n_parts = len(sk.data.splines)
        sel_idx = sk.cad_selected_part
        sel_txt = "Parte %d/%d" % (sel_idx + 1, n_parts) if (0 <= sel_idx < n_parts) else "Todas (%d)" % n_parts
        bsp = layout.box()
        rp_hdr = bsp.row(align=True)
        rp_hdr.operator("cad.cycle_part", text="", icon='TRIA_LEFT').step = -1
        rp_hdr.operator("cad.sketch_tool", text=sel_txt, icon='EYEDROPPER').tool = 'SELECT_PART'
        rp_hdr.operator("cad.cycle_part", text="", icon='TRIA_RIGHT').step = 1
        rp_hdr.operator("cad.select_part_idx", text="Todas").index = -1
        rp_hdr.operator("cad.delete_selected_part", text="", icon='TRASH')

        b2 = layout.box()
        rt = b2.row(align=True)
        rt.label(text="Dibujar (teclea medida + Enter)", icon='GREASEPENCIL')
        rt.prop(sc, "cad_construction", text="Const", toggle=True)
        g = b2.grid_flow(columns=2, align=True)
        g.operator("cad.sketch_tool", text="Linea", icon='CURVE_PATH').tool = 'LINE'
        g.operator("cad.sketch_tool", text="Circulo Centro", icon='MESH_CIRCLE').tool = 'CIRCLE_CENTER'
        g.operator("cad.sketch_tool", text="Circulo 2P").tool = 'CIRCLE_2PT'
        g.operator("cad.sketch_tool", text="Circulo 3P").tool = 'CIRCLE_3PT'
        g.operator("cad.sketch_tool", text="Rect 2P", icon='MESH_PLANE').tool = 'RECT_2PT'
        g.operator("cad.sketch_tool", text="Rect Centro").tool = 'RECT_CENTER'
        g.operator("cad.sketch_tool", text="Arco 3P", icon='SPHERECURVE').tool = 'ARC_3PT'
        g.operator("cad.sketch_tool", text="Arco Centro").tool = 'ARC_CENTER'
        g.operator("cad.sketch_tool", text="Arco Tangente").tool = 'ARC_TANGENT'
        g.operator("cad.sketch_tool", text="Poligono (%d)" % sc.cad_poly_sides, icon='OUTLINER_OB_MESH').tool = 'POLYGON'

        b3 = layout.box()
        b3.label(text="Recortar, Unir y Patrones", icon='MODIFIER')
        r_tr = b3.row(align=True)
        r_tr.operator("cad.sketch_tool", text="TRIM Exacto", icon='SCULPTMODE_HLT').tool = 'TRIM'
        r_tr.operator("cad.boolean_2d", text="Unir Todo (Solida)", icon='SELECT_EXTEND').mode = 'UNION'

        r_b2 = b3.row(align=True)
        r_b2.operator("cad.boolean_2d", text="Restar Ultima").mode = 'DIFF'
        r_b2.operator("cad.boolean_2d", text="Intersec").mode = 'INTERSECT'
        r_b2.operator("cad.weld_sketch", text="Soldar")

        r_fm = b3.row(align=True)
        r_fm.operator("cad.sketch_tool", text="Fillet", icon='MOD_BEVEL').tool = 'FILLET'
        r_fm.prop(sc, "cad_fillet_radius", text="R")
        r_fm.operator("cad.sketch_tool", text="Offset", icon='MOD_OFFSET').tool = 'OFFSET'
        r_fm.prop(sc, "cad_offset_dist", text="D")

        b3.operator("cad.sketch_tool", text="Mirror (Espejo)", icon='MOD_MIRROR').tool = 'MIRROR'

        bp_c = b3.box()
        bp_c.label(text="Circular Pattern [%s]" % sel_txt, icon='FORCE_VORTEX')
        bp_c.prop(sc, "cad_pat_center_mode", text="Centro")
        if sc.cad_pat_center_mode == 'OBJECT':
            bp_c.prop(sc, "cad_pat_center_obj", text="Objeto")
            bp_c.prop(sc, "cad_pat_obj_center_type", text="Punto")
        rc_p = bp_c.row(align=True)
        rc_p.prop(sc, "cad_pat_qty", text="Cant")
        rc_p.prop(sc, "cad_pat_angle_deg", text="Ang")
        rc_p.prop(sc, "cad_pat_centered", text="C", toggle=True)
        if sc.cad_pat_center_mode == 'CLICK':
            bp_c.operator("cad.sketch_tool", text="Circular Pattern (Clic Centro)", icon='EYEDROPPER').tool = 'CIRCULAR_PAT'
        else:
            bp_c.operator("cad.apply_circular_pattern_direct", text="Aplicar Circular Pattern", icon='PLAY')

        bp_r = b3.box()
        bp_r.label(text="Rectangular Pattern [%s]" % sel_txt, icon='MESH_GRID')
        r1 = bp_r.row(align=True)
        r1.prop(sc, "cad_rect_q1", text="D1")
        r1.prop(sc, "cad_rect_s1", text="Esp")
        r1.prop(sc, "cad_rect_c1", text="C", toggle=True)
        r2 = bp_r.row(align=True)
        r2.prop(sc, "cad_rect_q2", text="D2")
        r2.prop(sc, "cad_rect_s2", text="Esp")
        r2.prop(sc, "cad_rect_c2", text="C", toggle=True)
        bp_r.operator("cad.apply_rect_pattern_direct", text="Aplicar Rectangular Pattern", icon='PLAY')

        b4 = layout.box()
        b4.prop(sk.data, "extrude", text="Extruir Curva")
        b4.operator("cad.extrude_to_mesh", text="Convertir a Solido 3D", icon='MESH_CUBE')
        b4.operator("cad.finish_sketch", text="Terminar Boceto", icon='CHECKMARK')

    def _draw_surface(self, context, layout, sc):
        cand_sk = _resolve_sketch_to_edit(context)
        if cand_sk is not None:
            layout.operator("cad.edit_sketch", text="Volver a Editar Boceto (%s)" % cand_sk.name, icon='GREASEPENCIL')

        box_p = layout.box()
        box_p.label(text="Profiles (P1, P2, ...)", icon='OUTLINER_OB_CURVE')

        row = box_p.row()
        row.template_list(
            "XLOFT_UL_profiles", "",
            sc, "xloft_profiles",
            sc, "xloft_profiles_index",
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

        box_r = layout.box()
        box_r.label(text="Rails (R1, R2, ...)", icon='CURVE_PATH')

        row_r = box_r.row()
        row_r.template_list(
            "XLOFT_UL_rails", "",
            sc, "xloft_rails",
            sc, "xloft_rails_index",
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

        if 0 <= sc.xloft_rails_index < len(sc.xloft_rails):
            active_rail = sc.xloft_rails[sc.xloft_rails_index]
            sub = box_r.box()
            sub.label(text=f"Rail Settings: {active_rail.name}", icon='PREFERENCES')
            row_inputs = sub.row(align=True)
            row_inputs.prop(active_rail, "profile_a", text="P1")
            row_inputs.prop(active_rail, "profile_b", text="P2")

            n_prof = len(sc.xloft_profiles)
            pa, pb = active_rail.profile_a, active_rail.profile_b
            if pa == pb or pa > n_prof or pb > n_prof:
                sub.label(text="Invalid profile range!", icon='ERROR')
            else:
                sub.label(text=f"Connects: P{pa} <-> P{pb}", icon='LINKED')

        box_s = layout.box()
        box_s.label(text="Surface Settings", icon='MOD_SUBSURF')
        box_s.prop(sc, "xloft_cuts_v")
        box_s.prop(sc, "xloft_smooth")
        box_s.prop(sc, "xloft_tri_to_quad")

        col_gen = layout.column()
        col_gen.scale_y = 1.4
        col_gen.operator("xloft.generate_surface", text="Generate Surface", icon='SURFACE_DATA')

        bs = layout.box()
        bs.label(text="Surface Tools", icon='SURFACE_DATA')
        r_uv = bs.row(align=True)
        r_uv.prop(sc, "cad_surf_res_u", text="U")
        r_uv.prop(sc, "cad_surf_res_v", text="V")
        bs.prop(sc, "cad_surf_sharp_deg", text="Sharp Angle")
        col_s = bs.column(align=True)
        col_s.operator("cad.surface_extrude", icon='MOD_SOLIDIFY')
        col_s.operator("cad.surface_revolve", icon='FORCE_MAGNETIC')
        col_s.operator("cad.surface_sweep", icon='CURVE_PATH')
        col_s.operator("cad.surface_patch", icon='SURFACE_NCURVE')
        col_s.operator("cad.surface_offset", icon='MOD_OFFSET')


_persistent_draw_handle = None
_msgbus_owner = object()


def _on_active_obj_changed():
    ctx = bpy.context
    if ctx is None or ctx.scene is None:
        return
    ob = ctx.view_layer.objects.active
    if ob is not None and ob.type == 'CURVE' and ob.cad_is_sketch:
        if ctx.scene.cad_sketch != ob:
            ctx.scene.cad_sketch = ob


def _subscribe_msgbus():
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    bpy.msgbus.subscribe_rna(
        key=(bpy.types.LayerObjects, "active"),
        owner=_msgbus_owner,
        args=(),
        notify=_on_active_obj_changed,
    )


@persistent
def _on_load_post(_dummy):
    _subscribe_msgbus()


classes = (
    CAD_HistoryItem,
    XLOFT_ProfileItem,
    XLOFT_RailItem,
    XLOFT_UL_profiles,
    XLOFT_UL_rails,
    CAD_UL_sketch_history,
    CAD_OT_sketch_tool,
    CAD_OT_edit_sketch,
    CAD_OT_toggle_edit_points,
    CAD_OT_finish_sketch,
    CAD_OT_circle_at_cursor,
    CAD_OT_cursor_to_center,
    CAD_OT_select_part_idx,
    CAD_OT_cycle_part,
    CAD_OT_delete_selected_part,
    CAD_OT_apply_circular_pattern_direct,
    CAD_OT_apply_rect_pattern_direct,
    CAD_OT_boolean_2d,
    CAD_OT_history_undo,
    CAD_OT_history_redo,
    CAD_OT_history_jump,
    CAD_OT_new_sketch_on_face,
    CAD_OT_new_sketch_plane,
    CAD_OT_align_view_sketch,
    CAD_OT_toggle_fill,
    CAD_OT_weld_sketch,
    CAD_OT_extrude_to_mesh,
    XLOFT_OT_add_profile,
    XLOFT_OT_delete_profile,
    XLOFT_OT_move_profile,
    XLOFT_OT_clear_profiles,
    XLOFT_OT_add_rail,
    XLOFT_OT_delete_rail,
    XLOFT_OT_clear_rails,
    XLOFT_OT_generate_surface,
    CAD_OT_surface_extrude,
    CAD_OT_surface_revolve,
    CAD_OT_surface_sweep,
    CAD_OT_surface_patch,
    CAD_OT_surface_offset,
    CAD_PT_main_suite,
)


def register():
    global _persistent_draw_handle
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.cad_is_sketch = BoolProperty(default=False)
    bpy.types.Object.cad_is_loft_surface = BoolProperty(default=False)
    bpy.types.Object.cad_base_obj = PointerProperty(type=bpy.types.Object)
    bpy.types.Object.cad_source_sketch = PointerProperty(type=bpy.types.Object)
    bpy.types.Object.cad_selected_part = IntProperty(default=-1)
    bpy.types.Object.cad_history = CollectionProperty(type=CAD_HistoryItem)
    bpy.types.Object.cad_history_idx = IntProperty(default=-1)

    bpy.types.Scene.cad_ui_tab = EnumProperty(
        items=[('SKETCH', "Sketch 2D", "Dibujo CAD, Iman, Patrones e Historial"),
               ('SURFACE', "Superficies", "X-Loft con Mesh/Curves, Rieles, Sweep, Revolve, Patch")],
        default='SKETCH',
    )
    bpy.types.Scene.cad_sketch = PointerProperty(
        type=bpy.types.Object, name="Sketch", poll=lambda _s, ob: ob.type == 'CURVE'
    )
    bpy.types.Scene.cad_auto_align_view = BoolProperty(name="Auto-Vista", default=True)
    bpy.types.Scene.cad_show_hist_list = BoolProperty(name="Ver Lista Historial", default=False)
    bpy.types.Scene.cad_snap_enabled = BoolProperty(name="Iman Activo", default=True)
    bpy.types.Scene.cad_snap_strength = FloatProperty(name="Fuerza Iman", default=1.0, min=0.2, max=4.0)
    bpy.types.Scene.cad_quick_circle_r = FloatProperty(name="Radio Rapido", default=0.25, min=0.001, max=100.0, unit='LENGTH')

    bpy.types.Scene.cad_construction = BoolProperty(name="Construccion", default=False)
    bpy.types.Scene.cad_poly_sides = IntProperty(name="Lados", default=6, min=3, max=64)
    bpy.types.Scene.cad_fillet_radius = FloatProperty(name="Radio Fillet", default=0.05, min=0.001, max=10.0, unit='LENGTH')
    bpy.types.Scene.cad_offset_dist = FloatProperty(name="Distancia Offset", default=0.05, min=-10.0, max=10.0, unit='LENGTH')

    bpy.types.Scene.cad_pat_center_mode = EnumProperty(
        name="Modo Centro",
        items=[
            ('CURSOR', "Cursor 3D", "Usa el Cursor 3D de Blender como centro de giro"),
            ('OBJECT', "Objeto de Escena", "Usa un objeto Mesh/Empty de la escena como centro"),
            ('PART_CENTER', "Centro de la Parte", "Gira alrededor del centro de la parte seleccionada"),
            ('CLICK', "Clic en Vista", "Haz clic en el viewport para definir el centro"),
            ('ORIGIN', "Origen Sketch (0,0)", "Usa el origen local del boceto"),
        ],
        default='CURSOR',
    )
    bpy.types.Scene.cad_pat_center_obj = PointerProperty(type=bpy.types.Object, name="Objeto Centro")
    bpy.types.Scene.cad_pat_obj_center_type = EnumProperty(
        name="Punto del Objeto",
        items=[('GEOM', "Centro Geometrico (Malla)", ""), ('ORIGIN', "Origen del Objeto (Pivot)", "")],
        default='GEOM',
    )
    bpy.types.Scene.cad_pat_qty = IntProperty(name="Cantidad", default=6, min=2, max=64)
    bpy.types.Scene.cad_pat_angle_deg = FloatProperty(name="Angulo Total", default=360.0, min=-360.0, max=360.0)
    bpy.types.Scene.cad_pat_centered = BoolProperty(name="Centrado", default=False)

    bpy.types.Scene.cad_rect_q1 = IntProperty(name="Cant 1", default=3, min=1, max=32)
    bpy.types.Scene.cad_rect_s1 = FloatProperty(name="Esp 1", default=0.2, min=-50.0, max=50.0, unit='LENGTH')
    bpy.types.Scene.cad_rect_c1 = BoolProperty(name="Centrar 1", default=False)
    bpy.types.Scene.cad_rect_q2 = IntProperty(name="Cant 2", default=1, min=1, max=32)
    bpy.types.Scene.cad_rect_s2 = FloatProperty(name="Esp 2", default=0.2, min=-50.0, max=50.0, unit='LENGTH')
    bpy.types.Scene.cad_rect_c2 = BoolProperty(name="Centrar 2", default=False)
    bpy.types.Scene.cad_rect_angle = FloatProperty(name="Angulo Dir", default=0.0, min=-180.0, max=180.0)

    bpy.types.Scene.xloft_profiles = CollectionProperty(type=XLOFT_ProfileItem)
    bpy.types.Scene.xloft_profiles_index = IntProperty(default=0)
    bpy.types.Scene.xloft_rails = CollectionProperty(type=XLOFT_RailItem)
    bpy.types.Scene.xloft_rails_index = IntProperty(default=0)
    bpy.types.Scene.xloft_cuts_v = IntProperty(name="V Segments", default=10, min=1, max=64)
    bpy.types.Scene.xloft_smooth = IntProperty(name="Interior Smooth", default=4, min=0, max=50)
    bpy.types.Scene.xloft_tri_to_quad = BoolProperty(name="Tris to Quads", default=True)

    bpy.types.Scene.cad_surf_res_u = IntProperty(name="U", default=32, min=4, max=256)
    bpy.types.Scene.cad_surf_res_v = IntProperty(name="V", default=32, min=4, max=256)
    bpy.types.Scene.cad_surf_sharp_deg = FloatProperty(name="Sharp Angle", default=35.0, min=1.0, max=180.0)

    _persistent_draw_handle = bpy.types.SpaceView3D.draw_handler_add(
        _draw_persistent_selection_3d, (), 'WINDOW', 'POST_VIEW'
    )
    _subscribe_msgbus()
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)


def unregister():
    global _persistent_draw_handle
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if _persistent_draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_persistent_draw_handle, 'WINDOW')
        _persistent_draw_handle = None
    for p in (
        "cad_ui_tab", "cad_sketch", "cad_auto_align_view", "cad_show_hist_list",
        "cad_snap_enabled", "cad_snap_strength", "cad_quick_circle_r",
        "cad_construction", "cad_poly_sides", "cad_fillet_radius", "cad_offset_dist",
        "cad_pat_center_mode", "cad_pat_center_obj", "cad_pat_obj_center_type",
        "cad_pat_qty", "cad_pat_angle_deg", "cad_pat_centered",
        "cad_rect_q1", "cad_rect_s1", "cad_rect_c1", "cad_rect_q2", "cad_rect_s2",
        "cad_rect_c2", "cad_rect_angle",
        "xloft_profiles", "xloft_profiles_index", "xloft_rails", "xloft_rails_index",
        "xloft_cuts_v", "xloft_smooth", "xloft_tri_to_quad",
        "cad_surf_res_u", "cad_surf_res_v", "cad_surf_sharp_deg",
    ):
        if hasattr(bpy.types.Scene, p):
            delattr(bpy.types.Scene, p)
    for p in (
        "cad_is_sketch", "cad_is_loft_surface", "cad_base_obj", "cad_source_sketch",
        "cad_selected_part", "cad_history", "cad_history_idx",
    ):
        if hasattr(bpy.types.Object, p):
            delattr(bpy.types.Object, p)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()