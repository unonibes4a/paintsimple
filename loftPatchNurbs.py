bl_info = {
    "name": "Coons & NURBS CAD Studio (Unified)",
    "author": "Giovanni Rodríguez Díaz / Assistant",
    "version": (6, 1, 1),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Coons & NURBS",
    "description": "Unified Polygon Patch (Coons/Laplacian/Biharmonic), Native CAD NURBS Surfaces, Loft & Multi-Rail Sweep, and Mesh/Curve Utilities.",
    "category": "Add Mesh",
}

import math
import bpy
import bmesh
from mathutils import Vector
from collections import defaultdict
from itertools import permutations, product

try:
    import numpy as np
    NUMPY_OK = True
except ImportError:
    NUMPY_OK = False

STORED_PATH_POINTS = []


# ==============================================================================
# 1. GEOMETRY EXTRACTOR (CURVE: BEZIER / NURBS / POLY & MESH)
# ==============================================================================
class GeometryExtractor:
    """Extracts ordered 3D points and closed/open topology from Curve and Mesh objects."""

    @staticmethod
    def order_mesh_chain(verts, edges):
        adj = defaultdict(list)
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)

        if not adj:
            return verts, False

        ends = [v for v in adj if len(adj[v]) == 1]
        start = ends[0] if ends else next(iter(adj))

        visited = {start}
        order = [start]
        current = start

        while True:
            candidates = [n for n in adj[current] if n not in visited]
            if not candidates:
                break
            nxt = min(candidates, key=lambda n: (verts[n] - verts[current]).length)
            order.append(nxt)
            visited.add(nxt)
            current = nxt

        is_closed = (len(order) >= 3) and (order[0] in adj[order[-1]])
        return [verts[i] for i in order], is_closed

    @staticmethod
    def _sample_bezier_spline(spline, mat, steps_per_seg=8):
        bps = spline.bezier_points
        if len(bps) < 2:
            return [mat @ p.co for p in bps]

        from mathutils.geometry import interpolate_bezier
        pts = []
        count = len(bps) if spline.use_cyclic_u else len(bps) - 1
        for i in range(count):
            p0 = bps[i]
            p1 = bps[(i + 1) % len(bps)]
            seg = interpolate_bezier(
                mat @ p0.co,
                mat @ p0.handle_right,
                mat @ p1.handle_left,
                mat @ p1.co,
                steps_per_seg + 1,
            )
            pts.extend(seg[:-1])
        if not spline.use_cyclic_u:
            pts.append(mat @ bps[-1].co)
        return pts

    @staticmethod
    def _sample_nurbs_spline(spline, mat, steps=48):
        """Evaluates rational Blender NURBS spline (weights, cyclic, endpoint, order_u)."""
        raw_pts = [mat @ p.co.to_3d() for p in spline.points]
        raw_w = [float(p.co.w) for p in spline.points]
        n = len(raw_pts)
        if n < 2:
            return raw_pts

        p = min(max(1, spline.order_u - 1), n - 1)
        is_cyclic = bool(spline.use_cyclic_u)
        is_endpoint = bool(spline.use_endpoint_u)

        if is_cyclic:
            ext_pts = raw_pts + raw_pts[:p]
            ext_w = raw_w + raw_w[:p]
            knots = [float(k) for k in range(n + 2 * p + 1)]
            u_vals = [p + (k / steps) * n for k in range(steps)]
            num_ctrl = n + p
        elif is_endpoint:
            ext_pts = raw_pts
            ext_w = raw_w
            knots = CurveMathEngine.build_clamped_knots(n, p)
            u_vals = [k / (steps - 1) for k in range(steps)]
            num_ctrl = n
        else:
            ext_pts = raw_pts
            ext_w = raw_w
            knots = [float(k) for k in range(n + p + 1)]
            span = max(1e-6, float(n - p))
            u_vals = [p + (k / (steps - 1)) * span for k in range(steps)]
            num_ctrl = n

        out = []
        for u in u_vals:
            num = Vector((0.0, 0.0, 0.0))
            den = 0.0
            for i in range(num_ctrl):
                basis = CurveMathEngine.cox_de_boor(i, p, u, knots)
                if basis > 0.0:
                    bw = basis * ext_w[i]
                    num += ext_pts[i] * bw
                    den += bw
            out.append(num / den if den > 1e-12 else ext_pts[0].copy())
        return out

    @classmethod
    def extract(cls, obj, evaluate_curve=True):
        mat = obj.matrix_world
        points = []
        is_closed = False

        if obj.type == 'CURVE':
            for spline in obj.data.splines:
                pts_len = len(spline.bezier_points) if spline.type == 'BEZIER' else len(spline.points)
                if pts_len < 2:
                    continue
                is_closed = bool(spline.use_cyclic_u)
                if spline.type == 'BEZIER':
                    if evaluate_curve:
                        points = cls._sample_bezier_spline(spline, mat)
                    else:
                        points = [mat @ p.co for p in spline.bezier_points]
                elif spline.type == 'NURBS':
                    if evaluate_curve:
                        steps = max(32, len(spline.points) * 6)
                        points = cls._sample_nurbs_spline(spline, mat, steps=steps)
                    else:
                        points = [mat @ p.co.to_3d() for p in spline.points]
                else:  # POLY
                    points = [mat @ p.co.to_3d() for p in spline.points]
                break

        elif obj.type == 'MESH':
            if len(obj.data.polygons) > 0:
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                bm.verts.ensure_lookup_table()
                verts = [mat @ v.co for v in bm.verts]
                edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if len(e.link_faces) == 1]
                if not edges:
                    edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]
                bm.free()
            else:
                verts = [mat @ v.co for v in obj.data.vertices]
                edges = [tuple(e.vertices) for e in obj.data.edges]

            if edges:
                points, is_closed = cls.order_mesh_chain(verts, edges)
            else:
                points = verts

        if not points or len(points) < 2:
            raise ValueError(f"Object '{obj.name}' does not have enough points (minimum 2).")

        return points, is_closed

    @staticmethod
    def limit_points(points, max_pts):
        if len(points) > max_pts:
            if NUMPY_OK:
                indices = np.linspace(0, len(points) - 1, max_pts, dtype=int)
            else:
                indices = [round(i * (len(points) - 1) / (max_pts - 1)) for i in range(max_pts)]
            return [points[i] for i in indices]
        return points

    @staticmethod
    def align_open(ref, curve):
        d_fwd = (ref[0] - curve[0]).length_squared + (ref[-1] - curve[-1]).length_squared
        d_bwd = (ref[0] - curve[-1]).length_squared + (ref[-1] - curve[0]).length_squared
        return list(curve) if d_fwd <= d_bwd else list(reversed(curve))

    @staticmethod
    def align_closed(loop1, loop2):
        nu = len(loop1)
        best_dist = None
        best_loop = loop2
        for base in (loop2, list(reversed(loop2))):
            for shift in range(nu):
                rotated = base[shift:] + base[:shift]
                dist = sum((loop1[i] - rotated[i]).length_squared for i in range(nu))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_loop = rotated
        return best_loop


# ==============================================================================
# 2. CURVE & NURBS MATHEMATICAL ENGINE
# ==============================================================================
class CurveMathEngine:
    """Mathematical engine for boundary curves, resampling, Bishop frames, and NURBS fitting."""

    @staticmethod
    def interpolate_polynomial(points, target_n, degree=4):
        N = len(points)
        if N == 0:
            return []
        if N == 1:
            return [points[0].copy() for _ in range(target_n)]

        d_eff = min(max(1, degree), N - 1)
        if not NUMPY_OK or N == 2 or d_eff == 1:
            return [points[0].lerp(points[-1], i / (target_n - 1)) for i in range(target_n)]

        coords = np.array([[p.x, p.y, p.z] for p in points], dtype=float)
        p0, p1 = coords[0], coords[-1]

        t_in = np.linspace(0.0, 1.0, N)
        t_mid = t_in[1:-1]

        l_mid = (1.0 - t_mid)[:, None] * p0 + t_mid[:, None] * p1
        res_mid = coords[1:-1] - l_mid

        A = (t_mid * (1.0 - t_mid))[:, None] * np.vander(t_mid, d_eff - 1, increasing=True)
        coefs, _, _, _ = np.linalg.lstsq(A, res_mid, rcond=None)

        t_out = np.linspace(0.0, 1.0, target_n)
        l_out = (1.0 - t_out)[:, None] * p0 + t_out[:, None] * p1
        A_out = (t_out * (1.0 - t_out))[:, None] * np.vander(t_out, d_eff - 1, increasing=True)
        res_coords = l_out + np.dot(A_out, coefs)

        res = [Vector(coord) for coord in res_coords]
        res[0] = points[0].copy()
        res[-1] = points[-1].copy()
        return res

    @staticmethod
    def interpolate_catmull_rom(points, target_n, alpha=0.5):
        M = len(points)
        if M == 0:
            return []
        if M == 1:
            return [points[0].copy() for _ in range(target_n)]
        if M == 2:
            return [points[0].lerp(points[-1], i / (target_n - 1)) for i in range(target_n)]

        ext = [points[0] * 2.0 - points[1]] + list(points) + [points[-1] * 2.0 - points[-2]]

        def cr_seg(q0, q1, q2, q3, u):
            d01 = max((q1 - q0).length, 1e-5) ** alpha
            d12 = max((q2 - q1).length, 1e-5) ** alpha
            d23 = max((q3 - q2).length, 1e-5) ** alpha
            t0 = 0.0
            t1 = t0 + d01
            t2 = t1 + d12
            t3 = t2 + d23
            t = t1 + u * (t2 - t1)

            a1 = ((t1 - t) / (t1 - t0)) * q0 + ((t - t0) / (t1 - t0)) * q1
            a2 = ((t2 - t) / (t2 - t1)) * q1 + ((t - t1) / (t2 - t1)) * q2
            a3 = ((t3 - t) / (t3 - t2)) * q2 + ((t - t2) / (t3 - t2)) * q3
            b1 = ((t2 - t) / (t2 - t0)) * a1 + ((t - t0) / (t2 - t0)) * a2
            b2 = ((t3 - t) / (t3 - t1)) * a2 + ((t - t1) / (t3 - t1)) * a3
            return ((t2 - t) / (t2 - t1)) * b1 + ((t - t1) / (t2 - t1)) * b2

        accum = [0.0]
        for i in range(M - 1):
            accum.append(accum[-1] + max((points[i + 1] - points[i]).length, 1e-5))
        total = accum[-1]

        res = []
        seg = 0
        for k in range(target_n):
            s = (k / (target_n - 1)) * total
            while seg < M - 2 and accum[seg + 1] < s:
                seg += 1
            seg_len = accum[seg + 1] - accum[seg]
            u = (s - accum[seg]) / seg_len if seg_len > 1e-8 else 0.0
            res.append(cr_seg(ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3], u))

        res[0] = points[0].copy()
        res[-1] = points[-1].copy()
        return res

    @staticmethod
    def interpolate_cubic_spline(points, target_n):
        M = len(points)
        if M == 0:
            return []
        if M == 1:
            return [points[0].copy() for _ in range(target_n)]
        if M == 2 or not NUMPY_OK:
            return [points[0].lerp(points[-1], i / (target_n - 1)) for i in range(target_n)]

        coords = np.array([[p.x, p.y, p.z] for p in points], dtype=float)
        t = np.zeros(M, dtype=float)
        for i in range(M - 1):
            t[i + 1] = t[i] + max(np.linalg.norm(coords[i + 1] - coords[i]), 1e-5)
        t /= t[-1]

        h = np.diff(t)
        A = np.zeros((M, M), dtype=float)
        rhs = np.zeros((M, 3), dtype=float)
        A[0, 0] = 1.0
        A[-1, -1] = 1.0

        for i in range(1, M - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2.0 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]
            rhs[i] = 6.0 * ((coords[i + 1] - coords[i]) / h[i] - (coords[i] - coords[i - 1]) / h[i - 1])

        M_sec = np.linalg.solve(A, rhs)

        t_eval = np.linspace(0.0, 1.0, target_n)
        res = []
        seg = 0
        for s in t_eval:
            while seg < M - 2 and t[seg + 1] < s:
                seg += 1
            hi = h[seg]
            a = t[seg + 1] - s
            b = s - t[seg]
            pt = (
                (M_sec[seg] * (a ** 3) + M_sec[seg + 1] * (b ** 3)) / (6.0 * hi)
                + (coords[seg] / hi - M_sec[seg] * hi / 6.0) * a
                + (coords[seg + 1] / hi - M_sec[seg + 1] * hi / 6.0) * b
            )
            res.append(Vector(pt))

        res[0] = points[0].copy()
        res[-1] = points[-1].copy()
        return res

    @classmethod
    def evaluate_boundary(cls, points, target_n, edge_eq, max_pts, degree):
        if edge_eq == 'CATMULL_ROM':
            return cls.interpolate_catmull_rom(points, target_n)
        elif edge_eq == 'SPLINE_CUBICA':
            return cls.interpolate_cubic_spline(points, target_n)
        else:
            limited = GeometryExtractor.limit_points(points, max_pts)
            return cls.interpolate_polynomial(limited, target_n, degree=degree)

    @staticmethod
    def resample_open(points, count):
        M = len(points)
        if M == 0:
            return []
        if M == 1:
            return [points[0].copy() for _ in range(count)]
        if M == 2:
            return [points[0].lerp(points[-1], i / (count - 1)) for i in range(count)]

        accum = [0.0]
        for i in range(M - 1):
            accum.append(accum[-1] + max((points[i + 1] - points[i]).length, 1e-6))
        total = accum[-1]
        if total < 1e-8:
            return [points[0].copy() for _ in range(count)]

        res = [points[0].copy()]
        seg = 0
        for k in range(1, count - 1):
            target = (k / (count - 1)) * total
            while seg < M - 2 and accum[seg + 1] < target:
                seg += 1
            seg_len = accum[seg + 1] - accum[seg]
            t = (target - accum[seg]) / seg_len if seg_len > 1e-8 else 0.0
            res.append(points[seg].lerp(points[seg + 1], t))
        res.append(points[-1].copy())
        return res

    @staticmethod
    def resample_closed(points, count):
        M = len(points)
        if M == 0:
            return []
        if M == 1:
            return [points[0].copy() for _ in range(count)]

        closed = list(points) + [points[0]]
        accum = [0.0]
        for i in range(M):
            accum.append(accum[-1] + max((closed[i + 1] - closed[i]).length, 1e-6))
        total = accum[-1]
        if total < 1e-8:
            return [points[0].copy() for _ in range(count)]

        res = []
        seg = 0
        for k in range(count):
            target = (k / count) * total
            while seg < M - 1 and accum[seg + 1] < target:
                seg += 1
            seg_len = accum[seg + 1] - accum[seg]
            t = (target - accum[seg]) / seg_len if seg_len > 1e-8 else 0.0
            res.append(closed[seg].lerp(closed[seg + 1], t))
        return res

    @staticmethod
    def straight_line(a, b, n):
        return [a.lerp(b, i / (n - 1)) for i in range(n)]

    # --- NURBS B-Spline Math ---
    @staticmethod
    def build_clamped_knots(n_ctrl, degree):
        interior_count = max(0, n_ctrl - degree - 1)
        if interior_count > 0:
            if NUMPY_OK:
                interior = list(np.linspace(0.0, 1.0, interior_count + 2))[1:-1]
            else:
                interior = [k / (interior_count + 1) for k in range(1, interior_count + 1)]
        else:
            interior = []
        return [0.0] * (degree + 1) + interior + [1.0] * (degree + 1)

    @staticmethod
    def greville_abscissae(knots, n_ctrl, degree):
        return [sum(knots[i + 1: i + degree + 1]) / degree for i in range(n_ctrl)]

    @classmethod
    def cox_de_boor(cls, i, p, u, knots):
        if p == 0:
            if knots[i] <= u < knots[i + 1]:
                return 1.0
            if u == knots[-1] and knots[i + 1] == knots[-1] and knots[i] < knots[i + 1]:
                return 1.0
            return 0.0

        left = 0.0
        d1 = knots[i + p] - knots[i]
        if d1 > 1e-12:
            left = ((u - knots[i]) / d1) * cls.cox_de_boor(i, p - 1, u, knots)

        right = 0.0
        d2 = knots[i + p + 1] - knots[i + 1]
        if d2 > 1e-12:
            right = ((knots[i + p + 1] - u) / d2) * cls.cox_de_boor(i + 1, p - 1, u, knots)

        return left + right

    @classmethod
    def fit_curve_control_points(cls, points, degree, periodic=False):
        n = len(points)
        p = min(max(1, degree), n - 1)
        if not NUMPY_OK or n <= 2 or p == 1:
            return [pt.copy() for pt in points]

        coords = np.array([[pt.x, pt.y, pt.z] for pt in points], dtype=float)

        if periodic:
            uni_knots = [float(k) for k in range(p + 2)]
            center = (p + 1) * 0.5
            half = p // 2
            offsets = list(range(-half, half + 1))
            weights = [cls.cox_de_boor(0, p, center + off, uni_knots) for off in offsets]

            A = np.zeros((n, n), dtype=float)
            for row in range(n):
                for off, w in zip(offsets, weights):
                    A[row, (row + off) % n] += w
            ctrl = np.linalg.solve(A, coords)
            return [Vector(c) for c in ctrl]

        knots = cls.build_clamped_knots(n, p)
        params = cls.greville_abscissae(knots, n, p)
        A = np.zeros((n, n), dtype=float)
        for row, u in enumerate(params):
            for col in range(n):
                A[row, col] = cls.cox_de_boor(col, p, u, knots)

        ctrl = np.linalg.solve(A, coords)
        res = [Vector(c) for c in ctrl]
        res[0] = points[0].copy()
        res[-1] = points[-1].copy()
        return res

    @classmethod
    def fit_surface_grid(cls, grid, deg_u, deg_v, cyclic_u=False, cyclic_v=False):
        nv = len(grid)
        nu = len(grid[0])

        u_fitted = [
            cls.fit_curve_control_points(grid[j], deg_u, periodic=cyclic_u)
            for j in range(nv)
        ]

        uv_fitted = [[None] * nu for _ in range(nv)]
        for i in range(nu):
            col = [u_fitted[j][i] for j in range(nv)]
            col_ctrl = cls.fit_curve_control_points(col, deg_v, periodic=cyclic_v)
            for j in range(nv):
                uv_fitted[j][i] = col_ctrl[j]

        return uv_fitted

    @staticmethod
    def parallel_transport_frames(pts):
        M = len(pts)
        if M < 2:
            return [(Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)))]

        tangents = []
        for j in range(M):
            if j == 0:
                t = pts[1] - pts[0]
            elif j == M - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[j + 1] - pts[j - 1]
            if t.length < 1e-8:
                t = tangents[-1] if tangents else Vector((0.0, 0.0, 1.0))
            else:
                t = t.normalized()
            tangents.append(t)

        t0 = tangents[0]
        ref = Vector((1.0, 0.0, 0.0)) if abs(t0.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        n0 = t0.cross(ref).normalized()
        b0 = t0.cross(n0).normalized()
        frames = [(t0, n0, b0)]

        for j in range(1, M):
            t_prev = tangents[j - 1]
            t_curr = tangents[j]
            q = t_prev.rotation_difference(t_curr)
            n_curr = (q @ frames[-1][1]).normalized()
            b_curr = t_curr.cross(n_curr).normalized()
            n_curr = b_curr.cross(t_curr).normalized()
            frames.append((t_curr, n_curr, b_curr))

        return frames


# ==============================================================================
# 3. SURFACE GRID BUILDER & MESH SOLVERS
# ==============================================================================
class SurfaceGridBuilder:
    """Builds 2D point grids, polygon meshes, N-sided patches, Laplacian/Biharmonic solvers, and Lofts."""

    @staticmethod
    def order_loop(curves):
        N = len(curves)
        if N < 2:
            raise ValueError("At least 2 curves are required.")

        def cost(order, dirs):
            total = 0.0
            for k in range(N):
                a = order[k]
                b = order[(k + 1) % N]
                end_a = curves[a][-1] if dirs[k] else curves[a][0]
                kb = (k + 1) % N
                start_b = curves[b][0] if dirs[kb] else curves[b][-1]
                total += (end_a - start_b).length
            return total

        if N <= 6:
            best = None
            for perm in permutations(range(1, N)):
                order = (0,) + perm
                for dirs in product((True, False), repeat=N):
                    c = cost(order, dirs)
                    if best is None or c < best[0]:
                        best = (c, order, dirs)
            _, order, dirs = best
        else:
            order = [0]
            dirs = [True]
            free = set(range(1, N))
            cur_end = curves[0][-1]
            while free:
                best_c = None
                for i in free:
                    for fwd in (True, False):
                        start = curves[i][0] if fwd else curves[i][-1]
                        d = (cur_end - start).length
                        if best_c is None or d < best_c[0]:
                            best_c = (d, i, fwd)
                _, i, fwd = best_c
                order.append(i)
                dirs.append(fwd)
                free.remove(i)
                cur_end = curves[i][-1] if fwd else curves[i][0]

        directions = {idx: ('forward' if d else 'backward') for idx, d in zip(order, dirs)}
        return list(order), directions

    @staticmethod
    def coons_bilinear_mesh(bottom, top, left, right, nu, nv):
        P00, P10 = bottom[0], bottom[-1]
        P01, P11 = top[0], top[-1]
        verts = []
        for i in range(nu):
            u = i / (nu - 1)
            for j in range(nv):
                v = j / (nv - 1)
                bilinear = (
                    (1 - u) * (1 - v) * P00
                    + u * (1 - v) * P10
                    + (1 - u) * v * P01
                    + u * v * P11
                )
                verts.append((1 - v) * bottom[i] + v * top[i] + (1 - u) * left[j] + u * right[j] - bilinear)

        faces = []
        for i in range(nu - 1):
            for j in range(nv - 1):
                idx = i * nv + j
                faces.append([idx, idx + 1, idx + nv + 1, idx + nv])
        return verts, faces

    @staticmethod
    def coons_bilinear_grid(bottom, top, left, right):
        nu = len(bottom)
        nv = len(left)
        P00, P10 = bottom[0], bottom[-1]
        P01, P11 = top[0], top[-1]
        grid = []
        for j in range(nv):
            v = j / (nv - 1)
            row = []
            for i in range(nu):
                u = i / (nu - 1)
                bilinear = (
                    (1 - u) * (1 - v) * P00
                    + u * (1 - v) * P10
                    + (1 - u) * v * P01
                    + u * v * P11
                )
                row.append((1 - v) * bottom[i] + v * top[i] + (1 - u) * left[j] + u * right[j] - bilinear)
            grid.append(row)
        return grid

    @classmethod
    def build_quad_mesh(cls, ordered_curves, nu, nv):
        N = len(ordered_curves)
        if N == 2:
            bottom = ordered_curves[0]
            top = list(reversed(ordered_curves[1]))
            left = CurveMathEngine.straight_line(bottom[0], top[0], nv)
            right = CurveMathEngine.straight_line(bottom[-1], top[-1], nv)
        elif N == 3:
            bottom = ordered_curves[0]
            right = ordered_curves[1]
            top = list(reversed(ordered_curves[2]))
            left = CurveMathEngine.straight_line(bottom[0], top[0], nv)
        else:
            bottom = ordered_curves[0]
            right = ordered_curves[1]
            top = list(reversed(ordered_curves[2]))
            left = list(reversed(ordered_curves[3]))
        return cls.coons_bilinear_mesh(bottom, top, left, right, nu, nv)

    @classmethod
    def build_fan_mesh(cls, ordered_curves, nu, nv):
        N = len(ordered_curves)
        P = [c[0] for c in ordered_curves]
        center = sum(P, Vector((0.0, 0.0, 0.0))) / N

        all_verts = []
        all_faces = []
        for i in range(N):
            Pi = P[i]
            Pi1 = P[(i + 1) % N]
            bottom = ordered_curves[i]
            right = CurveMathEngine.straight_line(Pi1, center, nv)
            top = CurveMathEngine.straight_line(Pi, center, nu)
            left = [Pi] * nv
            verts, faces = cls.coons_bilinear_mesh(bottom, top, left, right, nu, nv)
            offset = len(all_verts)
            all_verts.extend(verts)
            all_faces.extend([[idx + offset for idx in f] for f in faces])
        return all_verts, all_faces

    @staticmethod
    def build_nsided_ring_mesh(ordered_curves, nu, nv):
        N = len(ordered_curves)
        corners = [
            (ordered_curves[(i - 1) % N][-1] + ordered_curves[i][0]) * 0.5
            for i in range(N)
        ]

        perimeter = []
        for i in range(N):
            c = ordered_curves[i]
            perimeter.append(corners[i])
            for k in range(1, nu - 1):
                perimeter.append(c[k])

        M = len(perimeter)
        center = sum(perimeter, Vector((0.0, 0.0, 0.0))) / M

        verts = []
        rings = max(1, nv - 1)
        for j in range(rings):
            t = j / rings
            for k in range(M):
                verts.append(perimeter[k].lerp(center, t))

        idx_center = len(verts)
        verts.append(center.copy())

        faces = []
        for j in range(rings - 1):
            for k in range(M):
                k_next = (k + 1) % M
                a = j * M + k
                b = j * M + k_next
                c = (j + 1) * M + k_next
                d = (j + 1) * M + k
                faces.append([a, b, c, d])

        last_ring = (rings - 1) * M
        for k in range(M):
            k_next = (k + 1) % M
            faces.append([last_ring + k, last_ring + k_next, idx_center])

        return verts, faces

    @staticmethod
    def build_closed_bridge_mesh(loop1, loop2, nv):
        nu = len(loop1)
        verts = []
        for i in range(nu):
            for j in range(nv):
                verts.append(loop1[i].lerp(loop2[i], j / (nv - 1)))

        faces = []
        for i in range(nu):
            i_next = (i + 1) % nu
            for j in range(nv - 1):
                a = i * nv + j
                b = i * nv + (j + 1)
                c = i_next * nv + (j + 1)
                d = i_next * nv + j
                faces.append([a, b, c, d])
        return verts, faces

    @staticmethod
    def solve_interior_surface(verts, faces, mode, iterations):
        if mode == 'COONS_BILINEAL':
            return verts

        V = len(verts)
        adj = [set() for _ in range(V)]
        edge_count = defaultdict(int)

        for f in faces:
            L = len(f)
            for i in range(L):
                a, b = f[i], f[(i + 1) % L]
                adj[a].add(b)
                adj[b].add(a)
                key = (a, b) if a < b else (b, a)
                edge_count[key] += 1

        boundary = set()
        for (a, b), cnt in edge_count.items():
            if cnt == 1:
                boundary.add(a)
                boundary.add(b)

        I = sorted(i for i in range(V) if i not in boundary and len(adj[i]) > 0)
        if not I:
            return verts
        B = sorted(boundary)

        if not NUMPY_OK:
            res = [v.copy() for v in verts]
            for _ in range(iterations):
                for i in I:
                    nbs = adj[i]
                    avg = Vector((0.0, 0.0, 0.0))
                    for nb in nbs:
                        avg += res[nb]
                    res[i] = avg / len(nbs)
            return res

        coords = np.array([[v.x, v.y, v.z] for v in verts], dtype=float)
        I_arr = np.array(I, dtype=int)
        B_arr = np.array(B, dtype=int)

        if mode == 'LAPLACIANO':
            if len(I) <= 800:
                idx_map = {v: pos for pos, v in enumerate(I)}
                nI = len(I)
                A = np.zeros((nI, nI), dtype=float)
                rhs = np.zeros((nI, 3), dtype=float)
                for row, i in enumerate(I):
                    nbs = adj[i]
                    deg = float(len(nbs))
                    A[row, row] = 1.0
                    for nb in nbs:
                        if nb in idx_map:
                            A[row, idx_map[nb]] = -1.0 / deg
                        else:
                            rhs[row] += coords[nb] / deg
                coords[I_arr] = np.linalg.solve(A, rhs)
            else:
                deg = np.array([max(1, len(adj[i])) for i in range(V)], dtype=float)
                eu, ev = [], []
                for i in range(V):
                    for nb in adj[i]:
                        eu.append(i)
                        ev.append(nb)
                eu = np.array(eu, dtype=int)
                ev = np.array(ev, dtype=int)
                for _ in range(iterations):
                    acc = np.zeros_like(coords)
                    np.add.at(acc, eu, coords[ev])
                    coords[I_arr] = acc[I_arr] / deg[I_arr, None]

        elif mode == 'BIARMONICO':
            if V <= 900:
                L = np.zeros((V, V), dtype=float)
                for i in range(V):
                    nbs = adj[i]
                    L[i, i] = float(len(nbs))
                    for nb in nbs:
                        L[i, nb] = -1.0
                M = L.T @ L
                M_II = M[np.ix_(I_arr, I_arr)]
                M_IB = M[np.ix_(I_arr, B_arr)]
                coords[I_arr] = np.linalg.solve(M_II, -M_IB @ coords[B_arr])
            else:
                deg = np.array([len(adj[i]) for i in range(V)], dtype=float)
                eu, ev = [], []
                for i in range(V):
                    for nb in adj[i]:
                        eu.append(i)
                        ev.append(nb)
                eu = np.array(eu, dtype=int)
                ev = np.array(ev, dtype=int)

                def apply_L(X):
                    Y = deg[:, None] * X
                    np.add.at(Y, eu, -X[ev])
                    return Y

                def apply_M_II(X_I):
                    Z = np.zeros((V, 3), dtype=float)
                    Z[I_arr] = X_I
                    return apply_L(apply_L(Z))[I_arr]

                Z_b = np.zeros((V, 3), dtype=float)
                Z_b[B_arr] = coords[B_arr]
                rhs = -apply_L(apply_L(Z_b))[I_arr]

                x = coords[I_arr].copy()
                r = rhs - apply_M_II(x)
                p = r.copy()
                rsold = np.sum(r * r, axis=0)

                for _ in range(iterations):
                    Ap = apply_M_II(p)
                    denom = np.sum(p * Ap, axis=0)
                    alpha = np.where(denom > 1e-14, rsold / denom, 0.0)
                    x = x + alpha * p
                    r = r - alpha * Ap
                    rsnew = np.sum(r * r, axis=0)
                    if np.max(rsnew) < 1e-12:
                        break
                    beta = np.where(rsold > 1e-14, rsnew / rsold, 0.0)
                    p = r + beta * p
                    rsold = rsnew
                coords[I_arr] = x

        return [Vector(c) for c in coords]

    @classmethod
    def build_nurbs_boundary_grid(cls, raw_data, nu, nv):
        N = len(raw_data)
        raw_pts = [p for p, _ in raw_data]
        closed_flags = [c for _, c in raw_data]

        if N == 2 and closed_flags[0] and closed_flags[1]:
            loop1 = CurveMathEngine.resample_closed(raw_pts[0], nu)
            loop2 = CurveMathEngine.resample_closed(raw_pts[1], nu)
            loop2 = GeometryExtractor.align_closed(loop1, loop2)
            grid = [
                [loop1[i].lerp(loop2[i], j / (nv - 1)) for i in range(nu)]
                for j in range(nv)
            ]
            return grid, True, False

        order, dirs = cls.order_loop(raw_pts)
        ordered = []
        for pos, idx in enumerate(order):
            pts = list(raw_pts[idx])
            if dirs[idx] == 'backward':
                pts = list(reversed(pts))
            target_len = nu if (N == 2 or pos in (0, 2)) else nv
            ordered.append(CurveMathEngine.resample_open(pts, target_len))

        if N == 2:
            bottom = ordered[0]
            top = list(reversed(ordered[1]))
            left = CurveMathEngine.straight_line(bottom[0], top[0], nv)
            right = CurveMathEngine.straight_line(bottom[-1], top[-1], nv)
        elif N == 3:
            bottom = ordered[0]
            right = ordered[1]
            top = list(reversed(ordered[2]))
            left = CurveMathEngine.straight_line(bottom[0], top[0], nv)
        else:
            bottom = ordered[0]
            right = ordered[1]
            top = list(reversed(ordered[2]))
            left = list(reversed(ordered[3]))

        return cls.coons_bilinear_grid(bottom, top, left, right), False, False

    @staticmethod
    def _rail_touches_profiles(r_span, pa, pb):
        ca = sum(pa, Vector((0.0, 0.0, 0.0))) / len(pa)
        cb = sum(pb, Vector((0.0, 0.0, 0.0))) / len(pb)
        size_a = max((p - ca).length for p in pa)
        size_b = max((p - cb).length for p in pb)
        d_a = min((p - r_span[0]).length for p in pa)
        d_b = min((p - r_span[-1]).length for p in pb)
        return (d_a <= max(0.05, size_a * 0.25)) and (d_b <= max(0.05, size_b * 0.25))

    @staticmethod
    def _transport_profile(profile, rail_pts, from_end=False):
        frames = CurveMathEngine.parallel_transport_frames(rail_pts)
        M = len(rail_pts)
        anchor = M - 1 if from_end else 0
        centro = sum(profile, Vector((0.0, 0.0, 0.0))) / len(profile)
        max_ext = max((p - centro).length for p in profile)
        min_dist = min((p - rail_pts[anchor]).length for p in profile)
        pivot = rail_pts[anchor].copy() if min_dist <= max_ext * 2.5 + 0.1 else centro

        t0, n0, b0 = frames[anchor]
        local_coords = [((p - pivot).dot(t0), (p - pivot).dot(n0), (p - pivot).dot(b0)) for p in profile]

        rings = []
        for j in range(M):
            tj, nj, bj = frames[j]
            orig = rail_pts[j]
            rings.append([orig + u * tj + v * nj + w * bj for (u, v, w) in local_coords])
        return rings

    @staticmethod
    def _sweep_relative_1rail(pa, pb, r_span):
        nv = len(r_span)
        nu = len(pa)
        frames = CurveMathEngine.parallel_transport_frames(r_span)
        t_ini, t_fin = frames[0][0], frames[-1][0]
        ca = sum(pa, Vector((0.0, 0.0, 0.0))) / nu
        cb = sum(pb, Vector((0.0, 0.0, 0.0))) / nu

        rings = []
        for j in range(nv):
            v = j / (nv - 1)
            t_curr = frames[j][0]
            q_fwd = t_ini.rotation_difference(t_curr)
            q_bwd = t_fin.rotation_difference(t_curr)
            delta = r_span[j] - r_span[0].lerp(r_span[-1], v)

            ring = []
            for i in range(nu):
                pa_rot = ca + (q_fwd @ (pa[i] - ca))
                pb_rot = cb + (q_bwd @ (pb[i] - cb))
                ring.append(pa_rot.lerp(pb_rot, v) + delta)
            rings.append(ring)
        return rings

    @staticmethod
    def _split_rail_spans(rail_raw, profiles_slice, nv, eval_fn):
        num_spans = len(profiles_slice) - 1
        if num_spans <= 1:
            return [eval_fn(rail_raw, nv)]

        dens = max(120, num_spans * nv * 4)
        rail_dense = eval_fn(rail_raw, dens)

        cuts = [0]
        for k in range(1, num_spans):
            pk = profiles_slice[k]
            prev = cuts[-1] + 1
            max_idx = dens - (num_spans - k)
            best_idx = prev
            best_d = None
            for idx in range(prev, max_idx + 1):
                d = min((rail_dense[idx] - p).length_squared for p in pk)
                if best_d is None or d < best_d:
                    best_d = d
                    best_idx = idx
            cuts.append(best_idx)
        cuts.append(dens - 1)

        return [
            eval_fn(rail_dense[cuts[k]:cuts[k + 1] + 1], nv)
            for k in range(num_spans)
        ]

    @staticmethod
    def _rbf_weights(u, u_rails, is_closed):
        M = len(u_rails)
        if M == 1:
            return [1.0]
        g = []
        for r in range(M):
            prod = 1.0
            for s in range(M):
                if r == s:
                    continue
                d = abs(math.sin(math.pi * (u - u_rails[s]))) if is_closed else abs(u - u_rails[s])
                prod *= d * d
            g.append(prod)
        total = sum(g)
        if total < 1e-12:
            best = min(range(M), key=lambda r: abs(u - u_rails[r]))
            return [1.0 if r == best else 0.0 for r in range(M)]
        return [val / total for val in g]

    @staticmethod
    def rings_to_mesh(rings, closed_u):
        nu = len(rings[0])
        nv_total = len(rings)
        verts = []
        for j in range(nv_total):
            verts.extend(rings[j])

        faces = []
        max_i = nu if closed_u else nu - 1
        for j in range(nv_total - 1):
            row0 = j * nu
            row1 = (j + 1) * nu
            for i in range(max_i):
                i_next = (i + 1) % nu
                faces.append([row0 + i, row0 + i_next, row1 + i_next, row1 + i])
        return verts, faces

    @classmethod
    def build_loft_and_rails_grid(
        cls,
        profile_objs,
        rail_specs,
        nu,
        nv,
        rail_mode='AUTO',
        edge_eq='CATMULL_ROM',
        max_pts=5,
        degree=4,
    ):
        if not profile_objs:
            raise ValueError("Add at least 1 profile to the Profiles list.")
        if len(profile_objs) == 1 and not rail_specs:
            raise ValueError("With only 1 profile, you need to add at least 1 rail.")

        def eval_open(pts, n):
            return CurveMathEngine.evaluate_boundary(pts, n, edge_eq, max_pts, degree)

        raw_profiles = []
        closed_flags = []
        for obj in profile_objs:
            pts, is_c = GeometryExtractor.extract(obj, evaluate_curve=True)
            raw_profiles.append(pts)
            closed_flags.append(is_c)

        cyclic_u = all(closed_flags)
        profiles = []
        for idx, (pts, is_c) in enumerate(zip(raw_profiles, closed_flags)):
            if is_c:
                res = CurveMathEngine.resample_closed(pts, nu)
                if idx > 0:
                    res = GeometryExtractor.align_closed(profiles[-1], res)
            else:
                res = eval_open(pts, nu)
                if idx > 0:
                    res = GeometryExtractor.align_open(profiles[-1], res)
            profiles.append(res)

        K = len(profiles)

        if K == 1:
            r_obj = rail_specs[0][0]
            r_raw, r_closed = GeometryExtractor.extract(r_obj, evaluate_curve=True)
            if r_closed:
                rail = CurveMathEngine.resample_closed(r_raw, nv)
            else:
                rail = eval_open(r_raw, nv)
                if (rail[-1] - profiles[0][0]).length < (rail[0] - profiles[0][0]).length:
                    rail = list(reversed(rail))

            rings = cls._transport_profile(profiles[0], rail, from_end=False)
            return rings, cyclic_u, r_closed

        spans = defaultdict(list)
        for r_obj, p_start, p_end in rail_specs:
            a = max(0, min(K - 1, p_start - 1))
            b = max(0, min(K - 1, p_end - 1))
            if a == b:
                continue
            if a > b:
                a, b = b, a

            r_raw, _ = GeometryExtractor.extract(r_obj, evaluate_curve=True)
            d_ini = min((r_raw[0] - p).length_squared for p in profiles[a])
            d_fin = min((r_raw[-1] - p).length_squared for p in profiles[a])
            if d_fin < d_ini:
                r_raw = list(reversed(r_raw))

            sub_rails = cls._split_rail_spans(r_raw, profiles[a:b + 1], nv, eval_open)
            for offset_s, r_span in enumerate(sub_rails):
                s_idx = a + offset_s
                pa = profiles[s_idx]
                i_attach = min(range(nu), key=lambda i: (pa[i] - r_span[0]).length_squared)
                u_attach = (i_attach / nu) if cyclic_u else (i_attach / (nu - 1))
                spans[s_idx].append((u_attach, r_span))

        if not any(spans.values()):
            if K == 2:
                rings = [
                    [profiles[0][i].lerp(profiles[1][i], j / (nv - 1)) for i in range(nu)]
                    for j in range(nv)
                ]
            else:
                total_v = (K - 1) * (nv - 1) + 1
                cols = [
                    eval_open([profiles[k][i] for k in range(K)], total_v)
                    for i in range(nu)
                ]
                rings = [[cols[i][j] for i in range(nu)] for j in range(total_v)]
            return rings, cyclic_u, False

        full_rings = []
        for s in range(K - 1):
            pa, pb = profiles[s], profiles[s + 1]
            r_list = spans.get(s, [])

            if not r_list:
                sub = [
                    [pa[i].lerp(pb[i], j / (nv - 1)) for i in range(nu)]
                    for j in range(nv)
                ]
            elif len(r_list) == 1:
                _, r_span = r_list[0]
                if rail_mode == 'EXACTO':
                    exact = True
                elif rail_mode == 'GUIA':
                    exact = False
                else:
                    exact = cls._rail_touches_profiles(r_span, pa, pb)

                if exact:
                    fwd = cls._transport_profile(pa, r_span, from_end=False)
                    bwd = cls._transport_profile(pb, r_span, from_end=True)
                    sub = [
                        [fwd[j][i].lerp(bwd[j][i], j / (nv - 1)) for i in range(nu)]
                        for j in range(nv)
                    ]
                else:
                    sub = cls._sweep_relative_1rail(pa, pb, r_span)
            else:
                unique_rails = []
                for u_r, r_span in r_list:
                    if not any(abs(u_r - u_ex) < 1e-4 for u_ex, _, _ in unique_rails):
                        if rail_mode == 'EXACTO':
                            ex = True
                        elif rail_mode == 'GUIA':
                            ex = False
                        else:
                            ex = cls._rail_touches_profiles(r_span, pa, pb)
                        unique_rails.append((u_r, r_span, ex))

                u_vals = [u_r for u_r, _, _ in unique_rails]
                sub = []
                for j in range(nv):
                    v = j / (nv - 1)
                    q_base = [pa[i].lerp(pb[i], v) for i in range(nu)]
                    deltas = []
                    for u_r, r_span, ex in unique_rails:
                        if ex:
                            idx_r = round(u_r * (nu if cyclic_u else (nu - 1))) % nu
                            deltas.append(r_span[j] - q_base[idx_r])
                        else:
                            deltas.append(r_span[j] - r_span[0].lerp(r_span[-1], v))

                    ring = []
                    for i in range(nu):
                        u = (i / nu) if cyclic_u else (i / (nu - 1))
                        ws = cls._rbf_weights(u, u_vals, cyclic_u)
                        disp = Vector((0.0, 0.0, 0.0))
                        for w, d in zip(ws, deltas):
                            disp += w * d
                        ring.append(q_base[i] + disp)
                    sub.append(ring)

            if s > 0:
                sub = sub[1:]
            full_rings.extend(sub)

        return full_rings, cyclic_u, False


# ==============================================================================
# 4. BLENDER OBJECT & COLLECTION FACTORY
# ==============================================================================
class BlenderObjectFactory:
    """Manages dedicated collection, auto-numbered naming, Mesh creation, and Native NURBS Surfaces."""

    COLLECTION_NAME = "Coons & NURBS"

    @staticmethod
    def _is_in_scene(col, root):
        if col.name in root.children:
            return True
        return any(BlenderObjectFactory._is_in_scene(col, child) for child in root.children)

    @classmethod
    def get_collection(cls, context):
        col = bpy.data.collections.get(cls.COLLECTION_NAME)
        if col is None:
            col = bpy.data.collections.new(cls.COLLECTION_NAME)
        if not cls._is_in_scene(col, context.scene.collection):
            context.scene.collection.children.link(col)
        return col

    @staticmethod
    def get_unique_name(base="Coons_Surf"):
        if (
            base not in bpy.data.objects
            and base not in bpy.data.meshes
            and base not in bpy.data.curves
        ):
            return base
        i = 1
        while True:
            cand = f"{base}_{i:03d}"
            if (
                cand not in bpy.data.objects
                and cand not in bpy.data.meshes
                and cand not in bpy.data.curves
            ):
                return cand
            i += 1

    @classmethod
    def create_mesh_object(cls, context, verts, faces, weld=False, base_name="Coons_Surf"):
        col = cls.get_collection(context)
        name = cls.get_unique_name(base_name)

        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.update()

        if weld:
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

        for poly in mesh.polygons:
            poly.use_smooth = True

        obj = bpy.data.objects.new(name, mesh)
        col.objects.link(obj)

        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return obj

    @classmethod
    def create_nurbs_surface(
        cls,
        context,
        grid,
        deg_u=3,
        deg_v=3,
        res_u=12,
        res_v=12,
        cyclic_u=False,
        cyclic_v=False,
        exact_fit=True,
        base_name="NURBS_Surf",
    ):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        nv = len(grid)
        nu = len(grid[0])

        deg_u = min(max(1, deg_u), min(5, nu - 1))
        deg_v = min(max(1, deg_v), min(5, nv - 1))

        if exact_fit:
            ctrl_grid = CurveMathEngine.fit_surface_grid(grid, deg_u, deg_v, cyclic_u, cyclic_v)
        else:
            ctrl_grid = grid

        col = cls.get_collection(context)
        name = cls.get_unique_name(base_name)

        surf_data = bpy.data.curves.new(name=name, type='SURFACE')
        surf_data.dimensions = '3D'

        spline = surf_data.splines.new('NURBS')
        spline.points.add(nu - 1)
        spline.order_u = 2
        spline.order_v = 2

        obj = bpy.data.objects.new(name, surf_data)
        col.objects.link(obj)

        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj

        if nv > 1:
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.curve.select_all(action='SELECT')
            for _ in range(nv - 1):
                bpy.ops.curve.extrude()
            bpy.ops.object.mode_set(mode='OBJECT')

        spline = obj.data.splines[0]
        pts = spline.points
        actual_u = spline.point_count_u
        actual_v = spline.point_count_v

        if len(pts) != nu * nv:
            raise RuntimeError(
                f"Surface grid mismatch: expected {nu}x{nv}={nu * nv} points, "
                f"got {actual_u}x{actual_v}={len(pts)}."
            )

        if actual_u == nu and actual_v == nv:
            for v in range(nv):
                for u in range(nu):
                    pt = ctrl_grid[v][u]
                    pts[v * nu + u].co = (pt.x, pt.y, pt.z, 1.0)
            d_u, d_v = deg_u, deg_v
            c_u, c_v = cyclic_u, cyclic_v
            r_u, r_v = res_u, res_v
        else:
            for v in range(nv):
                for u in range(nu):
                    pt = ctrl_grid[v][u]
                    pts[u * nv + v].co = (pt.x, pt.y, pt.z, 1.0)
            d_u, d_v = deg_v, deg_u
            c_u, c_v = cyclic_v, cyclic_u
            r_u, r_v = res_v, res_u

        spline.use_cyclic_u = c_u
        spline.use_cyclic_v = c_v
        spline.use_endpoint_u = not c_u
        spline.use_endpoint_v = not c_v

        spline.order_u = min(d_u + 1, actual_u, 6)
        spline.order_v = min(d_v + 1, actual_v, 6)

        spline.resolution_u = r_u
        spline.resolution_v = r_v
        spline.use_smooth = True

        obj.data.update_tag()
        return obj


# ==============================================================================
# 5. PROPERTY GROUPS & UI LISTS
# ==============================================================================
class COONS_PG_ProfileItem(bpy.types.PropertyGroup):
    obj: bpy.props.PointerProperty(name="Profile", type=bpy.types.Object)


class COONS_PG_RailItem(bpy.types.PropertyGroup):
    obj: bpy.props.PointerProperty(name="Rail", type=bpy.types.Object)
    from_profile: bpy.props.IntProperty(
        name="From P",
        description="Start profile index (P1, P2, ...)",
        default=1, min=1, max=999,
    )
    to_profile: bpy.props.IntProperty(
        name="To P",
        description="End profile index (P1, P2, ...)",
        default=2, min=1, max=999,
    )


class COONS_UL_Profiles(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if item.obj is not None:
            ic = 'CURVE_DATA' if item.obj.type == 'CURVE' else 'MESH_DATA'
            layout.label(text=f"P{index + 1}: {item.obj.name}", icon=ic)
        else:
            layout.label(text=f"P{index + 1}: (Missing object)", icon='ERROR')


class COONS_UL_Rails(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        if item.obj is not None:
            ic = 'CURVE_DATA' if item.obj.type == 'CURVE' else 'MESH_DATA'
            row.label(text=f"R{index + 1}: {item.obj.name}", icon=ic)
        else:
            row.label(text=f"R{index + 1}: (Missing)", icon='ERROR')
        row.label(text=f"[P{item.from_profile} → P{item.to_profile}]")


# ==============================================================================
# 6. OPERATORS: MESH PATCH & PRESETS
# ==============================================================================
class COONS_OT_preset_all_around(bpy.types.Operator):
    bl_idname = "coons_studio.preset_all_around"
    bl_label = "Best All-Around"
    bl_description = "Applies the best all-around mesh settings: Biharmonic + Catmull-Rom + 16x16 + 120 iterations"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene
        s.coons_surf_eq = 'BIARMONICO'
        s.coons_edge_eq = 'CATMULL_ROM'
        s.coons_res_u = 16
        s.coons_res_v = 16
        s.coons_max_sides = 8
        s.coons_solver_iters = 120
        self.report({'INFO'}, "Preset 'Best All-Around' applied.")
        return {'FINISHED'}


class COONS_OT_preset_default(bpy.types.Operator):
    bl_idname = "coons_studio.preset_default"
    bl_label = "★ Default"
    bl_description = "Restores original default settings (Coons Bilinear + Pure Polynomial)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene
        s.coons_surf_eq = 'COONS_BILINEAL'
        s.coons_edge_eq = 'POLINOMICO'
        s.coons_res_u = 14
        s.coons_res_v = 14
        s.coons_max_sides = 8
        s.coons_solver_iters = 80
        s.coons_max_pts = 5
        s.coons_poly_deg = 4
        self.report({'INFO'}, "Original '★ Default' settings restored.")
        return {'FINISHED'}


class COONS_OT_mesh_patch(bpy.types.Operator):
    bl_idname = "coons_studio.mesh_patch"
    bl_label = "Generate Mesh Patch (2-N)"
    bl_description = "Generates a polygon Mesh patch from 2 to N selected curves/meshes"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        s = context.scene
        objs = [o for o in context.selected_objects if o.type in ('CURVE', 'MESH')]
        if len(objs) < 2 or len(objs) > s.coons_max_sides:
            self.report({'ERROR'}, f"Select between 2 and {s.coons_max_sides} curves/meshes.")
            return {'CANCELLED'}

        nu = s.coons_res_u
        nv = s.coons_res_v
        edge_eq = s.coons_edge_eq
        surf_eq = s.coons_surf_eq
        max_pts = s.coons_max_pts
        deg = s.coons_poly_deg
        iters = s.coons_solver_iters

        try:
            raw_data = [GeometryExtractor.extract(o, evaluate_curve=True) for o in objs]
            N = len(raw_data)
            raw_pts = [p for p, _ in raw_data]
            closed_flags = [c for _, c in raw_data]

            if N == 2 and closed_flags[0] and closed_flags[1]:
                loop1 = CurveMathEngine.resample_closed(raw_pts[0], nu)
                loop2 = CurveMathEngine.resample_closed(raw_pts[1], nu)
                loop2 = GeometryExtractor.align_closed(loop1, loop2)
                verts, faces = SurfaceGridBuilder.build_closed_bridge_mesh(loop1, loop2, nv)
                verts = SurfaceGridBuilder.solve_interior_surface(verts, faces, surf_eq, iters)
                obj = BlenderObjectFactory.create_mesh_object(context, verts, faces, weld=False, base_name="Coons_Surf")
            else:
                for_order = [GeometryExtractor.limit_points(p, max_pts) for p in raw_pts] if edge_eq == 'POLINOMICO' else raw_pts
                order, dirs = SurfaceGridBuilder.order_loop(for_order)

                ordered = []
                for pos, idx in enumerate(order):
                    pts = list(raw_pts[idx])
                    if dirs[idx] == 'backward':
                        pts = list(reversed(pts))
                    target_len = nu if (N == 2 or N > 4 or pos in (0, 2)) else nv
                    ordered.append(CurveMathEngine.evaluate_boundary(pts, target_len, edge_eq, max_pts, deg))

                if N <= 4:
                    verts, faces = SurfaceGridBuilder.build_quad_mesh(ordered, nu, nv)
                    verts = SurfaceGridBuilder.solve_interior_surface(verts, faces, surf_eq, iters)
                    obj = BlenderObjectFactory.create_mesh_object(context, verts, faces, weld=False, base_name="Coons_Surf")
                elif surf_eq == 'COONS_BILINEAL':
                    verts, faces = SurfaceGridBuilder.build_fan_mesh(ordered, nu, nv)
                    obj = BlenderObjectFactory.create_mesh_object(context, verts, faces, weld=True, base_name="Coons_Surf")
                else:
                    verts, faces = SurfaceGridBuilder.build_nsided_ring_mesh(ordered, nu, nv)
                    verts = SurfaceGridBuilder.solve_interior_surface(verts, faces, surf_eq, iters)
                    obj = BlenderObjectFactory.create_mesh_object(context, verts, faces, weld=False, base_name="Coons_Surf")
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        self.report({'INFO'}, f"Mesh '{obj.name}' created in '{BlenderObjectFactory.COLLECTION_NAME}'.")
        return {'FINISHED'}


# ==============================================================================
# 7. OPERATORS: NATIVE NURBS CAD SURFACES
# ==============================================================================
class COONS_OT_nurbs_patch(bpy.types.Operator):
    bl_idname = "coons_studio.nurbs_patch"
    bl_label = "Generate NURBS Patch (2-4)"
    bl_description = "Creates a native NURBS Surface from 2, 3, or 4 selected curves/meshes"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        s = context.scene
        objs = [o for o in context.selected_objects if o.type in ('CURVE', 'MESH')]
        if len(objs) < 2 or len(objs) > 4:
            self.report({'ERROR'}, "Select 2, 3, or 4 curves/meshes for a NURBS Patch.")
            return {'CANCELLED'}

        try:
            raw_data = [GeometryExtractor.extract(o, evaluate_curve=True) for o in objs]
            grid, cyc_u, cyc_v = SurfaceGridBuilder.build_nurbs_boundary_grid(
                raw_data,
                s.coons_nurbs_sample_u,
                s.coons_nurbs_sample_v,
            )
            obj = BlenderObjectFactory.create_nurbs_surface(
                context,
                grid,
                deg_u=s.coons_nurbs_deg_u,
                deg_v=s.coons_nurbs_deg_v,
                res_u=s.coons_nurbs_res_u,
                res_v=s.coons_nurbs_res_v,
                cyclic_u=cyc_u,
                cyclic_v=cyc_v,
                exact_fit=(s.coons_nurbs_fit_mode == 'EXACT_FIT'),
                base_name="NURBS_Patch",
            )
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        self.report({'INFO'}, f"NURBS Surface '{obj.name}' created in '{BlenderObjectFactory.COLLECTION_NAME}'.")
        return {'FINISHED'}


class COONS_OT_nurbs_apply_resolution(bpy.types.Operator):
    bl_idname = "coons_studio.nurbs_apply_resolution"
    bl_label = "Update Selected NURBS"
    bl_description = "Updates U/V display resolution and degree on selected native NURBS Surface objects"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return any(o.type == 'SURFACE' for o in context.selected_objects)

    def execute(self, context):
        s = context.scene
        updated = 0
        for obj in context.selected_objects:
            if obj.type != 'SURFACE':
                continue
            for spline in obj.data.splines:
                if spline.type == 'NURBS':
                    spline.resolution_u = s.coons_nurbs_res_u
                    spline.resolution_v = s.coons_nurbs_res_v
                    spline.order_u = min(s.coons_nurbs_deg_u + 1, spline.point_count_u, 6)
                    spline.order_v = min(s.coons_nurbs_deg_v + 1, spline.point_count_v, 6)
                    updated += 1
            obj.data.update_tag()
        self.report({'INFO'}, f"Updated {updated} NURBS spline(s).")
        return {'FINISHED'}


class COONS_OT_nurbs_to_mesh(bpy.types.Operator):
    bl_idname = "coons_studio.nurbs_to_mesh"
    bl_label = "Convert NURBS to Mesh"
    bl_description = "Converts selected native NURBS Surface objects into clean Mesh geometry"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return any(o.type == 'SURFACE' for o in context.selected_objects)

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        keep = context.scene.coons_nurbs_keep_original
        surfs = [o for o in context.selected_objects if o.type == 'SURFACE']
        depsgraph = context.evaluated_depsgraph_get()
        col = BlenderObjectFactory.get_collection(context)

        created = []
        for src in surfs:
            eval_obj = src.evaluated_get(depsgraph)
            mesh_eval = bpy.data.meshes.new_from_object(eval_obj, depsgraph=depsgraph)
            name = BlenderObjectFactory.get_unique_name(f"{src.name}_Mesh")
            mesh_eval.name = name

            new_obj = bpy.data.objects.new(name, mesh_eval)
            new_obj.matrix_world = src.matrix_world.copy()
            col.objects.link(new_obj)
            created.append(new_obj)

            if not keep:
                src.hide_set(True)

        for o in context.selected_objects:
            o.select_set(False)
        for o in created:
            o.select_set(True)
        if created:
            context.view_layer.objects.active = created[-1]

        self.report({'INFO'}, f"Converted {len(created)} NURBS surface(s) to Mesh.")
        return {'FINISHED'}


# ==============================================================================
# 8. OPERATORS: LOFT & MULTI-RAIL SWEEP (MESH & NATIVE NURBS)
# ==============================================================================
class COONS_OT_loft_mesh(bpy.types.Operator):
    bl_idname = "coons_studio.loft_mesh"
    bl_label = "Loft → Mesh"
    bl_description = "Generates a polygon Mesh Loft / Sweep from stored Profiles and ranged Rails"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        s = context.scene
        profile_objs = [item.obj for item in s.coons_profiles if item.obj is not None]
        rail_specs = [(item.obj, item.from_profile, item.to_profile) for item in s.coons_rails if item.obj is not None]

        try:
            rings, cyc_u, cyc_v = SurfaceGridBuilder.build_loft_and_rails_grid(
                profile_objs,
                rail_specs,
                s.coons_res_u,
                s.coons_res_v,
                rail_mode=s.coons_rail_mode,
                edge_eq=s.coons_edge_eq,
                max_pts=s.coons_max_pts,
                degree=s.coons_poly_deg,
            )
            if cyc_v:
                rings.append([p.copy() for p in rings[0]])
            verts, faces = SurfaceGridBuilder.rings_to_mesh(rings, cyc_u)
            obj = BlenderObjectFactory.create_mesh_object(context, verts, faces, weld=cyc_v, base_name="Coons_Loft")
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        self.report({'INFO'}, f"Mesh '{obj.name}' created in '{BlenderObjectFactory.COLLECTION_NAME}'.")
        return {'FINISHED'}


class COONS_OT_loft_nurbs(bpy.types.Operator):
    bl_idname = "coons_studio.loft_nurbs"
    bl_label = "Loft → Native NURBS"
    bl_description = "Generates a native NURBS Surface Loft / Sweep from stored Profiles and ranged Rails"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        s = context.scene
        profile_objs = [item.obj for item in s.coons_profiles if item.obj is not None]
        rail_specs = [(item.obj, item.from_profile, item.to_profile) for item in s.coons_rails if item.obj is not None]

        try:
            grid, cyc_u, cyc_v = SurfaceGridBuilder.build_loft_and_rails_grid(
                profile_objs,
                rail_specs,
                s.coons_nurbs_sample_u,
                s.coons_nurbs_sample_v,
                rail_mode=s.coons_rail_mode,
                edge_eq='CATMULL_ROM',
                max_pts=50,
                degree=3,
            )
            obj = BlenderObjectFactory.create_nurbs_surface(
                context,
                grid,
                deg_u=s.coons_nurbs_deg_u,
                deg_v=s.coons_nurbs_deg_v,
                res_u=s.coons_nurbs_res_u,
                res_v=s.coons_nurbs_res_v,
                cyclic_u=cyc_u,
                cyclic_v=cyc_v,
                exact_fit=(s.coons_nurbs_fit_mode == 'EXACT_FIT'),
                base_name="NURBS_Loft",
            )
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        self.report({'INFO'}, f"NURBS Surface '{obj.name}' created in '{BlenderObjectFactory.COLLECTION_NAME}'.")
        return {'FINISHED'}


class COONS_OT_add_profile(bpy.types.Operator):
    bl_idname = "coons_studio.add_profile"
    bl_label = "Add Profile"
    bl_description = "Stores selected curves/meshes as Profiles (P1, P2, ...)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene
        objs = [o for o in context.selected_objects if o.type in ('CURVE', 'MESH')]
        if not objs:
            self.report({'WARNING'}, "Select at least one curve or mesh.")
            return {'CANCELLED'}

        existing = {item.obj for item in s.coons_profiles if item.obj is not None}
        added = 0
        for o in objs:
            if o not in existing:
                item = s.coons_profiles.add()
                item.obj = o
                added += 1
        s.coons_profile_idx = max(0, len(s.coons_profiles) - 1)
        self.report({'INFO'}, f"Added {added} profile(s).")
        return {'FINISHED'}


class COONS_OT_del_profile(bpy.types.Operator):
    bl_idname = "coons_studio.del_profile"
    bl_label = "Remove Profile"
    bl_description = "Removes selected profile from the list"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene
        idx = s.coons_profile_idx
        if 0 <= idx < len(s.coons_profiles):
            s.coons_profiles.remove(idx)
            s.coons_profile_idx = max(0, min(idx, len(s.coons_profiles) - 1))
        return {'FINISHED'}


class COONS_OT_clear_profiles(bpy.types.Operator):
    bl_idname = "coons_studio.clear_profiles"
    bl_label = "Clear Profiles"
    bl_description = "Clears all stored profiles"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        context.scene.coons_profiles.clear()
        context.scene.coons_profile_idx = 0
        return {'FINISHED'}


class COONS_OT_move_profile(bpy.types.Operator):
    bl_idname = "coons_studio.move_profile"
    bl_label = "Move Profile"
    bl_description = "Reorders profile in the array (P1, P2, ...)"
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.EnumProperty(items=[('UP', "Up", ""), ('DOWN', "Down", "")])

    def execute(self, context):
        s = context.scene
        idx = s.coons_profile_idx
        n = len(s.coons_profiles)
        if n < 2:
            return {'CANCELLED'}
        new_idx = idx - 1 if self.direction == 'UP' else idx + 1
        if 0 <= new_idx < n:
            s.coons_profiles.move(idx, new_idx)
            s.coons_profile_idx = new_idx
        return {'FINISHED'}


class COONS_OT_add_rail(bpy.types.Operator):
    bl_idname = "coons_studio.add_rail"
    bl_label = "Add Rail"
    bl_description = "Stores selected curves/meshes as Rails (R1, R2, ...)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene
        objs = [o for o in context.selected_objects if o.type in ('CURVE', 'MESH')]
        if not objs:
            self.report({'WARNING'}, "Select at least one curve or mesh for the rail.")
            return {'CANCELLED'}

        existing = {item.obj for item in s.coons_rails if item.obj is not None}
        end_default = max(2, len(s.coons_profiles))
        added = 0
        for o in objs:
            if o not in existing:
                item = s.coons_rails.add()
                item.obj = o
                item.from_profile = 1
                item.to_profile = end_default
                added += 1
        s.coons_rail_idx = max(0, len(s.coons_rails) - 1)
        self.report({'INFO'}, f"Added {added} rail(s).")
        return {'FINISHED'}


class COONS_OT_del_rail(bpy.types.Operator):
    bl_idname = "coons_studio.del_rail"
    bl_label = "Remove Rail"
    bl_description = "Removes selected rail from the list"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene
        idx = s.coons_rail_idx
        if 0 <= idx < len(s.coons_rails):
            s.coons_rails.remove(idx)
            s.coons_rail_idx = max(0, min(idx, len(s.coons_rails) - 1))
        return {'FINISHED'}


class COONS_OT_clear_rails(bpy.types.Operator):
    bl_idname = "coons_studio.clear_rails"
    bl_label = "Clear Rails"
    bl_description = "Clears all stored rails"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        context.scene.coons_rails.clear()
        context.scene.coons_rail_idx = 0
        return {'FINISHED'}


# ==============================================================================
# 9. OPERATORS: UTILITIES (SIMPLIFY/SUBDIVIDE, REPAIR MESH, NURBS PATH)
# ==============================================================================
class COONS_OT_subdivide_simplify(bpy.types.Operator):
    bl_idname = "coons_studio.subdivide_simplify"
    bl_label = "Subdivide & Simplify Lines"
    bl_description = "Adjusts selected mesh or curve lines to an exact vertex count"
    bl_options = {'REGISTER', 'UNDO'}

    target_verts: bpy.props.IntProperty(
        name="Exact Vertex Count",
        description="Result will have exactly this many vertices. "
                    "If fewer, the longest edge is subdivided; if more, the line is simplified",
        default=10,
        min=2,
        soft_max=10000,
    )

    @staticmethod
    def _extract_points(obj):
        if obj.type == 'CURVE':
            pts_world, _ = GeometryExtractor.extract(obj, evaluate_curve=True)
            inv = obj.matrix_world.inverted()
            return [inv @ p for p in pts_world]

        me = obj.data
        in_edit = me.is_editmode
        bm = bmesh.from_edit_mesh(me) if in_edit else bmesh.new()
        if not in_edit:
            bm.from_mesh(me)

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

        if not bm.verts:
            if not in_edit:
                bm.free()
            return None

        ends = [v for v in bm.verts if len(v.link_edges) == 1]
        current = ends[0] if ends else bm.verts[0]

        points = []
        visited_edges = set()
        max_steps = len(bm.verts) + 10
        step = 0

        while current and step < max_steps:
            points.append(current.co.copy())
            nxt = None
            for edge in current.link_edges:
                if edge not in visited_edges:
                    nxt = edge.other_vert(current)
                    visited_edges.add(edge)
                    break
            current = nxt
            step += 1

        if not in_edit:
            bm.free()
        return points

    @staticmethod
    def _point_segment_dist(p, a, b):
        ab = b - a
        ap = p - a
        len_sq = ab.length_squared
        if len_sq == 0:
            return (p - a).length
        t = max(0.0, min(1.0, ap.dot(ab) / len_sq))
        return (p - (a + t * ab)).length

    @classmethod
    def _rdp(cls, pts, epsilon):
        if len(pts) < 3:
            return pts[:]
        d_max = 0.0
        index = 0
        for i in range(1, len(pts) - 1):
            d = cls._point_segment_dist(pts[i], pts[0], pts[-1])
            if d > d_max:
                index = i
                d_max = d
        if d_max > epsilon:
            left = cls._rdp(pts[:index + 1], epsilon)
            right = cls._rdp(pts[index:], epsilon)
            return left[:-1] + right
        return [pts[0], pts[-1]]

    @staticmethod
    def _resample(pts, count):
        if count < 2 or len(pts) < 2:
            return pts
        lengths = [0.0]
        total = 0.0
        for i in range(len(pts) - 1):
            total += (pts[i + 1] - pts[i]).length
            lengths.append(total)
        if total == 0:
            return [pts[0].copy() for _ in range(count)]

        step = total / (count - 1)
        out = [pts[0].copy()]
        idx = 0
        for i in range(1, count - 1):
            target = i * step
            while idx < len(lengths) - 2 and lengths[idx + 1] < target:
                idx += 1
            l0, l1 = lengths[idx], lengths[idx + 1]
            f = 0.0 if (l1 - l0) == 0 else (target - l0) / (l1 - l0)
            out.append(pts[idx].lerp(pts[idx + 1], f))
        out.append(pts[-1].copy())
        return out

    @classmethod
    def _simplify(cls, pts, target):
        if len(pts) <= 2 or target <= 2:
            return cls._resample(pts, target)
        tol = 0.00001
        best = pts[:]
        for _ in range(30):
            res = cls._rdp(pts, tol)
            if len(res) <= target:
                best = res
                break
            tol *= 1.4
        if len(best) != target:
            base = best if len(best) > 2 else pts
            return cls._resample(base, target)
        return best

    @staticmethod
    def _subdivide_longest(pts, target, matrix):
        pts = [p.copy() for p in pts]
        while len(pts) < target and len(pts) >= 2:
            longest = -1.0
            idx = 0
            for i in range(len(pts) - 1):
                l = ((matrix @ pts[i + 1]) - (matrix @ pts[i])).length
                if l > longest:
                    longest = l
                    idx = i
            pts.insert(idx + 1, pts[idx].lerp(pts[idx + 1], 0.5))
        return pts

    @staticmethod
    def _create_object(context, base_name, pts):
        name = BlenderObjectFactory.get_unique_name(f"{base_name}_simplified")
        me = bpy.data.meshes.new(name)
        ob = bpy.data.objects.new(name, me)
        col = BlenderObjectFactory.get_collection(context)
        col.objects.link(ob)

        bm = bmesh.new()
        last = None
        for p in pts:
            v = bm.verts.new(p)
            if last:
                bm.edges.new((last, v))
            last = v
        bm.to_mesh(me)
        bm.free()
        return ob

    def invoke(self, context, event):
        if not any(o.type in ('MESH', 'CURVE') for o in context.selected_objects):
            self.report({'WARNING'}, "Select at least one mesh or curve.")
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "target_verts")
        layout.label(text=f"Target: {self.target_verts} verts", icon='CHECKMARK')

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        selected = [o for o in context.selected_objects if o.type in ('MESH', 'CURVE')]
        if not selected:
            self.report({'WARNING'}, "Select at least one mesh or curve.")
            return {'CANCELLED'}

        for o in context.selected_objects:
            o.select_set(False)

        to_hide = []
        for obj in selected:
            pts = self._extract_points(obj)
            if not pts:
                continue

            if len(pts) < self.target_verts:
                final = self._subdivide_longest(pts, self.target_verts, obj.matrix_world)
            elif len(pts) > self.target_verts:
                final = self._simplify(pts, self.target_verts)
            else:
                final = pts

            base = obj.name.split("_simplified")[0]
            new_obj = self._create_object(context, base, final)
            new_obj.matrix_world = obj.matrix_world.copy()

            to_hide.append(obj)
            new_obj.select_set(True)
            context.view_layer.objects.active = new_obj

        for obj in to_hide:
            obj.hide_set(True)

        self.report({'INFO'}, f"Adjusted to exactly {self.target_verts} vertices.")
        return {'FINISHED'}


class COONS_OT_repair_mesh(bpy.types.Operator):
    bl_idname = "coons_studio.repair_mesh"
    bl_label = "Repair Mesh & Normals"
    bl_description = "Repairs corrupted normals, duplicate vertices, and shading on the active mesh"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object

        if bpy.ops.object.mode_set.poll():
            bpy.ops.object.mode_set(mode='OBJECT')

        if hasattr(obj.data, "attributes"):
            for attr in list(obj.data.attributes):
                if "normal" in attr.name.lower() and not getattr(attr, "is_internal", False):
                    try:
                        obj.data.attributes.remove(attr)
                    except Exception:
                        pass

        if hasattr(bpy.ops.mesh, "customdata_custom_split_normals_clear"):
            try:
                bpy.ops.mesh.customdata_custom_split_normals_clear()
            except Exception:
                pass

        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.remove_doubles(threshold=0.0001)
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode='OBJECT')

        try:
            bpy.ops.object.shade_auto_smooth()
        except Exception:
            bpy.ops.object.shade_smooth()
            if hasattr(obj.data, "use_auto_smooth"):
                obj.data.use_auto_smooth = True
                obj.data.auto_smooth_angle = 0.523599

        self.report({'INFO'}, "Mesh repaired successfully!")
        return {'FINISHED'}


class COONS_OT_path_store(bpy.types.Operator):
    bl_idname = "coons_studio.path_store"
    bl_label = "Store Selection (Edit)"
    bl_description = "Stores selected vertices/edges/faces in selection order"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global STORED_PATH_POINTS
        obj = context.edit_object
        if not obj or obj.type != 'MESH':
            self.report({'WARNING'}, "You must be in Edit Mode with a Mesh.")
            return {'CANCELLED'}

        bm = bmesh.from_edit_mesh(obj.data)
        matrix = obj.matrix_world
        history = [elem for elem in bm.select_history if elem.select]

        new_coords = []
        if history:
            for elem in history:
                if isinstance(elem, bmesh.types.BMVert):
                    new_coords.append(matrix @ elem.co)
                elif isinstance(elem, bmesh.types.BMEdge):
                    mid = (elem.verts[0].co + elem.verts[1].co) / 2.0
                    new_coords.append(matrix @ mid)
                elif isinstance(elem, bmesh.types.BMFace):
                    new_coords.append(matrix @ elem.calc_center_median())
        else:
            for v in bm.verts:
                if v.select:
                    new_coords.append(matrix @ v.co)

        if not new_coords:
            self.report({'WARNING'}, "No vertices/edges/faces selected.")
            return {'CANCELLED'}

        STORED_PATH_POINTS.extend(new_coords)
        self.report({'INFO'}, f"Stored {len(new_coords)} point(s). Total: {len(STORED_PATH_POINTS)}")
        return {'FINISHED'}


class COONS_OT_path_clear(bpy.types.Operator):
    bl_idname = "coons_studio.path_clear"
    bl_label = "Clear List"
    bl_description = "Clears the stored NURBS path points"

    def execute(self, context):
        global STORED_PATH_POINTS
        STORED_PATH_POINTS.clear()
        self.report({'INFO'}, "Point list cleared.")
        return {'FINISHED'}


class COONS_OT_path_create(bpy.types.Operator):
    bl_idname = "coons_studio.path_create"
    bl_label = "Create NURBS Path"
    bl_description = "Creates a NURBS Path curve passing through the stored points"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global STORED_PATH_POINTS
        if len(STORED_PATH_POINTS) < 2:
            self.report({'ERROR'}, "You need at least 2 stored points.")
            return {'CANCELLED'}

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bpy.ops.curve.primitive_nurbs_path_add(
            enter_editmode=False,
            align='WORLD',
            location=(0, 0, 0),
            scale=(1, 1, 1),
        )

        curve_obj = context.active_object
        curve_data = curve_obj.data

        name = BlenderObjectFactory.get_unique_name("Coons_Path")
        curve_obj.name = name
        curve_data.name = name

        col = BlenderObjectFactory.get_collection(context)
        for c in list(curve_obj.users_collection):
            c.objects.unlink(curve_obj)
        col.objects.link(curve_obj)

        curve_data.splines.clear()
        spline = curve_data.splines.new('NURBS')
        spline.points.add(len(STORED_PATH_POINTS) - 1)

        inv_matrix = curve_obj.matrix_world.inverted()
        for i, coord in enumerate(STORED_PATH_POINTS):
            local_coord = inv_matrix @ coord
            spline.points[i].co = (local_coord.x, local_coord.y, local_coord.z, 1.0)

        spline.order_u = min(4, len(STORED_PATH_POINTS))
        spline.use_endpoint_u = True

        self.report({'INFO'}, f"NURBS curve '{name}' created with {len(STORED_PATH_POINTS)} points.")
        return {'FINISHED'}


# ==============================================================================
# 10. UI PANELS (UNIFIED UNDER "Coons & NURBS", 100% ENGLISH)
# ==============================================================================
class COONS_PT_main_panel(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Coons & NURBS'
    bl_label = "Mesh Patch (2-N Sides)"

    def draw(self, context):
        layout = self.layout
        s = context.scene

        box_preset = layout.box()
        box_preset.label(text="Quick Presets:", icon='PRESET')
        row_p = box_preset.row(align=True)
        row_p.operator("coons_studio.preset_all_around", icon='SHADERFX', text="Best All-Around")
        row_p.operator("coons_studio.preset_default", icon='LOOP_BACK', text="★ Default")

        box_eq = layout.box()
        box_eq.label(text="Equation Selector:", icon='RNA')
        box_eq.prop(s, "coons_surf_eq", text="Patch")
        box_eq.prop(s, "coons_edge_eq", text="Edges")

        box_uv = layout.box()
        box_uv.label(text="Mesh U / V Resolution:", icon='GRID')
        row = box_uv.row(align=True)
        row.prop(s, "coons_res_u", text="U")
        row.prop(s, "coons_res_v", text="V")

        box_n = layout.box()
        box_n.label(text="N-Sided Patch & Solver:", icon='MESH_GRID')
        box_n.prop(s, "coons_max_sides", text="Max Sides (N)")
        if s.coons_surf_eq != 'COONS_BILINEAL':
            box_n.prop(s, "coons_solver_iters", text="Solver Iterations")

        if s.coons_edge_eq == 'POLINOMICO':
            box_p = layout.box()
            box_p.label(text="Pure Polynomial (Default):", icon='IPO_BEZIER')
            box_p.prop(s, "coons_max_pts", text="Max Points")
            box_p.prop(s, "coons_poly_deg", text="Poly Degree")

        layout.separator()
        col_act = layout.column()
        col_act.scale_y = 1.3
        col_act.operator("coons_studio.mesh_patch", icon='SURFACE_NCURVE', text="Generate Mesh Patch (2-N)")


class COONS_PT_nurbs_panel(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Coons & NURBS'
    bl_parent_id = "COONS_PT_main_panel"
    bl_label = "Native NURBS CAD (Plasticity)"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        s = context.scene

        box_fit = layout.box()
        box_fit.label(text="NURBS Mathematics:", icon='SURFACE_NSURFACE')
        box_fit.prop(s, "coons_nurbs_fit_mode", text="Fitting")
        row_deg = box_fit.row(align=True)
        row_deg.prop(s, "coons_nurbs_deg_u", text="Deg U")
        row_deg.prop(s, "coons_nurbs_deg_v", text="Deg V")

        box_ctrl = layout.box()
        box_ctrl.label(text="Control Grid Points:", icon='GRID')
        row_s = box_ctrl.row(align=True)
        row_s.prop(s, "coons_nurbs_sample_u", text="Pts U")
        row_s.prop(s, "coons_nurbs_sample_v", text="Pts V")

        box_res = layout.box()
        box_res.label(text="Live NURBS Resolution:", icon='MOD_SUBSURF')
        row_r = box_res.row(align=True)
        row_r.prop(s, "coons_nurbs_res_u", text="Res U")
        row_r.prop(s, "coons_nurbs_res_v", text="Res V")
        box_res.operator("coons_studio.nurbs_apply_resolution", icon='FILE_REFRESH', text="Update Selected NURBS")

        col_patch = layout.column()
        col_patch.scale_y = 1.2
        col_patch.operator("coons_studio.nurbs_patch", icon='SURFACE_NCYLINDER', text="Generate NURBS Patch (2-4)")

        box_bake = layout.box()
        box_bake.label(text="Mesh Export:", icon='MESH_DATA')
        box_bake.prop(s, "coons_nurbs_keep_original", text="Keep Original NURBS")
        box_bake.operator("coons_studio.nurbs_to_mesh", icon='MOD_REMESH', text="Convert NURBS to Mesh")


class COONS_PT_loft_panel(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Coons & NURBS'
    bl_parent_id = "COONS_PT_main_panel"
    bl_label = "Loft & Multi-Rail Sweep"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        s = context.scene

        box_p = layout.box()
        box_p.label(text=f"Profiles ({len(s.coons_profiles)}):", icon='OUTLINER_DATA_CURVE')
        row = box_p.row()
        row.template_list(
            "COONS_UL_Profiles", "",
            s, "coons_profiles",
            s, "coons_profile_idx",
            rows=3,
        )
        col_btn = row.column(align=True)
        col_btn.operator("coons_studio.add_profile", icon='ADD', text="")
        col_btn.operator("coons_studio.del_profile", icon='REMOVE', text="")
        col_btn.separator()
        col_btn.operator("coons_studio.move_profile", icon='TRIA_UP', text="").direction = 'UP'
        col_btn.operator("coons_studio.move_profile", icon='TRIA_DOWN', text="").direction = 'DOWN'
        col_btn.separator()
        col_btn.operator("coons_studio.clear_profiles", icon='TRASH', text="")

        box_r = layout.box()
        box_r.label(text=f"Rails ({len(s.coons_rails)}):", icon='MOD_CURVE')
        row_r = box_r.row()
        row_r.template_list(
            "COONS_UL_Rails", "",
            s, "coons_rails",
            s, "coons_rail_idx",
            rows=3,
        )
        col_rbtn = row_r.column(align=True)
        col_rbtn.operator("coons_studio.add_rail", icon='ADD', text="")
        col_rbtn.operator("coons_studio.del_rail", icon='REMOVE', text="")
        col_rbtn.separator()
        col_rbtn.operator("coons_studio.clear_rails", icon='TRASH', text="")

        idx_r = s.coons_rail_idx
        if 0 <= idx_r < len(s.coons_rails):
            rail = s.coons_rails[idx_r]
            sub = box_r.box()
            sub.label(text=f"Active Range for R{idx_r + 1}:", icon='ARROW_LEFTRIGHT')
            row_rng = sub.row(align=True)
            row_rng.prop(rail, "from_profile", text="From P")
            row_rng.prop(rail, "to_profile", text="To P")

        box_r.prop(s, "coons_rail_mode", text="Mode")

        layout.separator()
        row_go = layout.row(align=True)
        row_go.scale_y = 1.3
        row_go.operator("coons_studio.loft_mesh", icon='MESH_GRID', text="Loft → Mesh")
        row_go.operator("coons_studio.loft_nurbs", icon='SURFACE_NSURFACE', text="Loft → NURBS")


class COONS_PT_utilities_panel(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Coons & NURBS'
    bl_parent_id = "COONS_PT_main_panel"
    bl_label = "Utilities: Lines, Path & Repair"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        global STORED_PATH_POINTS

        box_tools = layout.box()
        box_tools.label(text="Mesh & Curve Tools:", icon='TOOL_SETTINGS')
        col_t = box_tools.column(align=True)
        col_t.operator("coons_studio.subdivide_simplify", icon='LINENUMBERS_ON', text="Subdivide & Simplify Lines")
        col_t.operator("coons_studio.repair_mesh", icon='AUTO', text="Repair Mesh & Normals!")

        box_path = layout.box()
        box_path.label(text="NURBS Path from Selection:", icon='CURVE_PATH')
        col_p = box_path.column(align=True)
        col_p.operator("coons_studio.path_store", icon='ADD', text="Store Selection (Edit)")
        col_p.operator("coons_studio.path_clear", icon='TRASH', text="Clear List")
        box_path.label(text=f"Stored Points: {len(STORED_PATH_POINTS)}")

        col_c = box_path.column()
        col_c.enabled = len(STORED_PATH_POINTS) >= 2
        col_c.operator("coons_studio.path_create", icon='CURVE_PATH', text="Create NURBS Path")


# ==============================================================================
# 11. REGISTRATION
# ==============================================================================
CLASSES = (
    COONS_PG_ProfileItem,
    COONS_PG_RailItem,
    COONS_UL_Profiles,
    COONS_UL_Rails,
    COONS_OT_preset_all_around,
    COONS_OT_preset_default,
    COONS_OT_mesh_patch,
    COONS_OT_nurbs_patch,
    COONS_OT_nurbs_apply_resolution,
    COONS_OT_nurbs_to_mesh,
    COONS_OT_loft_mesh,
    COONS_OT_loft_nurbs,
    COONS_OT_add_profile,
    COONS_OT_del_profile,
    COONS_OT_clear_profiles,
    COONS_OT_move_profile,
    COONS_OT_add_rail,
    COONS_OT_del_rail,
    COONS_OT_clear_rails,
    COONS_OT_subdivide_simplify,
    COONS_OT_repair_mesh,
    COONS_OT_path_store,
    COONS_OT_path_clear,
    COONS_OT_path_create,
    COONS_PT_main_panel,
    COONS_PT_nurbs_panel,
    COONS_PT_loft_panel,
    COONS_PT_utilities_panel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.coons_surf_eq = bpy.props.EnumProperty(
        name="Surface Equation",
        description="Equation used to fill the interior of polygon mesh patches",
        items=[
            ('COONS_BILINEAL', "Coons Bilinear ★ (Default)", "Classic bilinear Coons patch (default method)"),
            ('LAPLACIANO', "Laplacian (∇² = 0)", "Minimal-tension harmonic surface for 2..N sides"),
            ('BIARMONICO', "Biharmonic (∇⁴ = 0)", "Minimum-curvature elastic surface for 2..N sides (no center spike)"),
        ],
        default='COONS_BILINEAL',
    )
    bpy.types.Scene.coons_edge_eq = bpy.props.EnumProperty(
        name="Boundary Equation",
        description="Equation used to interpolate boundary curves for mesh generation",
        items=[
            ('POLINOMICO', "Pure Polynomial ★ (Default)", "Vandermonde / least-squares polynomial (default method)"),
            ('CATMULL_ROM', "Centripetal Catmull-Rom", "Passes through all real points without oscillating"),
            ('SPLINE_CUBICA', "Natural Cubic Spline (C²)", "Smooth C² cubic interpolation through all points"),
        ],
        default='POLINOMICO',
    )
    bpy.types.Scene.coons_res_u = bpy.props.IntProperty(
        name="U Resolution", description="Mesh vertices along U", default=14, min=3, max=200
    )
    bpy.types.Scene.coons_res_v = bpy.props.IntProperty(
        name="V Resolution", description="Mesh vertices along V", default=14, min=2, max=200
    )
    bpy.types.Scene.coons_max_sides = bpy.props.IntProperty(
        name="Max Sides (N)", description="Maximum number of curves/sides allowed", default=8, min=2, max=32
    )
    bpy.types.Scene.coons_solver_iters = bpy.props.IntProperty(
        name="Solver Iterations", description="Solver iterations used for large meshes", default=80, min=5, max=1000
    )
    bpy.types.Scene.coons_max_pts = bpy.props.IntProperty(
        name="Max Points", description="Maximum sampled control points per open curve", default=5, min=2, max=50
    )
    bpy.types.Scene.coons_poly_deg = bpy.props.IntProperty(
        name="Poly Degree", description="Polynomial degree (if lower than points-1, smooths via least squares)", default=4, min=1, max=20
    )

    bpy.types.Scene.coons_nurbs_fit_mode = bpy.props.EnumProperty(
        name="NURBS Fit Mode",
        description="How the NURBS control net is computed from the input curves",
        items=[
            ('EXACT_FIT', "Exact Surface Fit (CAD)", "Solves B-spline collocation so the NURBS surface passes through the curves"),
            ('DIRECT_CAGE', "Direct Control Cage", "Uses sampled points directly as the NURBS control net"),
        ],
        default='EXACT_FIT',
    )
    bpy.types.Scene.coons_nurbs_deg_u = bpy.props.IntProperty(
        name="Degree U", description="NURBS degree along U (3 = Cubic CAD standard, max 5)", default=3, min=1, max=5
    )
    bpy.types.Scene.coons_nurbs_deg_v = bpy.props.IntProperty(
        name="Degree V", description="NURBS degree along V (3 = Cubic CAD standard, max 5)", default=3, min=1, max=5
    )
    bpy.types.Scene.coons_nurbs_sample_u = bpy.props.IntProperty(
        name="Control Points U", description="Number of NURBS control points along U", default=12, min=4, max=100
    )
    bpy.types.Scene.coons_nurbs_sample_v = bpy.props.IntProperty(
        name="Control Points V", description="Number of NURBS control points along V", default=12, min=4, max=100
    )
    bpy.types.Scene.coons_nurbs_res_u = bpy.props.IntProperty(
        name="Display Resolution U", description="Live subdivision resolution per NURBS span along U", default=12, min=1, max=64
    )
    bpy.types.Scene.coons_nurbs_res_v = bpy.props.IntProperty(
        name="Display Resolution V", description="Live subdivision resolution per NURBS span along V", default=12, min=1, max=64
    )
    bpy.types.Scene.coons_nurbs_keep_original = bpy.props.BoolProperty(
        name="Keep Original NURBS", description="Keep the NURBS Surface visible after converting to Mesh", default=True
    )

    bpy.types.Scene.coons_rail_mode = bpy.props.EnumProperty(
        name="Rail Mode",
        description="How guide rails influence the loft",
        items=[
            ('AUTO', "Auto (Touch or Guide)", "Snaps to rail if touching profile; acts as relative guide if detached"),
            ('GUIA', "Relative Guide (No Intersect)", "Keeps profiles fixed and copies rail curvature even when offset"),
            ('EXACTO', "Exact Contact", "Forces the surface to pass through exact rail coordinates"),
        ],
        default='AUTO',
    )
    bpy.types.Scene.coons_profiles = bpy.props.CollectionProperty(type=COONS_PG_ProfileItem)
    bpy.types.Scene.coons_profile_idx = bpy.props.IntProperty(default=0)
    bpy.types.Scene.coons_rails = bpy.props.CollectionProperty(type=COONS_PG_RailItem)
    bpy.types.Scene.coons_rail_idx = bpy.props.IntProperty(default=0)


def unregister():
    del bpy.types.Scene.coons_rail_idx
    del bpy.types.Scene.coons_rails
    del bpy.types.Scene.coons_profile_idx
    del bpy.types.Scene.coons_profiles
    del bpy.types.Scene.coons_rail_mode

    del bpy.types.Scene.coons_nurbs_keep_original
    del bpy.types.Scene.coons_nurbs_res_v
    del bpy.types.Scene.coons_nurbs_res_u
    del bpy.types.Scene.coons_nurbs_sample_v
    del bpy.types.Scene.coons_nurbs_sample_u
    del bpy.types.Scene.coons_nurbs_deg_v
    del bpy.types.Scene.coons_nurbs_deg_u
    del bpy.types.Scene.coons_nurbs_fit_mode

    del bpy.types.Scene.coons_poly_deg
    del bpy.types.Scene.coons_max_pts
    del bpy.types.Scene.coons_solver_iters
    del bpy.types.Scene.coons_max_sides
    del bpy.types.Scene.coons_res_v
    del bpy.types.Scene.coons_res_u
    del bpy.types.Scene.coons_edge_eq
    del bpy.types.Scene.coons_surf_eq

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()