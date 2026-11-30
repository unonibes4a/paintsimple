bl_info = {
    "name": "Coons & NURBS CAD Studio (Unified)",
    "author": "Giovanni Rodríguez Díaz / Assistant",
    "version": (6, 2, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Coons & NURBS",
    "description": "Unified Polygon Patch (Coons/Laplacian/Biharmonic), Native CAD NURBS Surfaces, X-Loft (Profiles & Rails), and Mesh/Curve Utilities.",
    "category": "Add Mesh",
}

import json
import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.geometry import interpolate_bezier
from collections import defaultdict, deque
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
    """Mathematical engine for boundary curves, resampling, and NURBS fitting."""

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


# ==============================================================================
# 3. SURFACE GRID BUILDER & MESH SOLVERS
# ==============================================================================
class SurfaceGridBuilder:
    """Builds 2D point grids, polygon meshes, N-sided patches, and Laplacian/Biharmonic solvers."""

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
# 5. X-LOFT ENGINE (PROFILES & RAILS EXTRACTION, ALIGNMENT & GEOMETRY)
# ==============================================================================
def _xloft_get_constr_flags(curve_obj):
    """Compatibility: ignores construction splines if the curve comes from a CAD sketch."""
    try:
        return list(json.loads(str(curve_obj.get("cad_constr_flags", "[]"))))
    except Exception:
        return []


def _xloft_sel_part(obj):
    """Compatibility: selected part of a CAD sketch (-1 = none)."""
    try:
        return int(obj.get("cad_selected_part", -1))
    except Exception:
        return -1


def xloft_find_edge_components(edges):
    edge_set, visited, components = set(edges), set(), []
    for start_edge in edges:
        if start_edge in visited:
            continue
        comp, queue = [], deque([start_edge])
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
        is_closed, start = False, endpoints[0]
    elif len(endpoints) == 0 and len(adj) >= 3:
        is_closed, start = True, next(iter(adj.keys()))
    else:
        return None, False
    ordered, prev, curr = [start], None, start
    while True:
        next_v = next((n for n in adj[curr] if n != prev), None)
        if next_v is None or (is_closed and next_v == start):
            break
        ordered.append(next_v)
        prev, curr = curr, next_v
    return ordered, is_closed


def xloft_extract_chains_from_mesh_bm(bm, obj, edges):
    comps, chains = xloft_find_edge_components(edges), []
    active_elem = bm.select_history.active if hasattr(bm, "select_history") else None
    for comp in comps:
        verts, is_closed = xloft_order_chain(comp)
        if verts is None:
            return None, "Edge chain cannot have branches."
        is_act = active_elem is not None and (
            (isinstance(active_elem, bmesh.types.BMVert) and active_elem in verts)
            or (isinstance(active_elem, bmesh.types.BMEdge) and active_elem in comp)
        )
        chains.append({
            'coords': [obj.matrix_world @ v.co for v in verts],
            'is_closed': is_closed,
            'obj_name': obj.name,
            'obj_type': 'MESH',
            'indices': [v.index for v in verts],
            'spline_index': 0,
            'is_active': is_act,
        })
    if len(chains) == 2 and chains[0]['is_active'] and not chains[1]['is_active']:
        chains = [chains[1], chains[0]]
    return chains, None


def xloft_extract_chains_from_curve_obj(context, obj, selected_only=False):
    data, flags = obj.data, _xloft_get_constr_flags(obj)
    sel_idx = None
    if selected_only:
        sel_idx = set()
        for s_idx, sp in enumerate(data.splines):
            if s_idx < len(flags) and flags[s_idx]:
                continue
            if sp.type == 'BEZIER':
                has_sel = any(
                    bp.select_control_point or bp.select_left_handle or bp.select_right_handle
                    for bp in sp.bezier_points
                )
            else:
                has_sel = any(pt.select for pt in sp.points)
            if has_sel:
                sel_idx.add(s_idx)
        if not sel_idx:
            return None, "No selected spline points in Curve."

    if data.bevel_depth == 0.0 and data.extrude == 0.0 and sel_idx is None and not any(flags):
        eval_obj = obj.evaluated_get(context.evaluated_depsgraph_get())
        temp_mesh = eval_obj.to_mesh()
        if temp_mesh is not None:
            bm = bmesh.new()
            bm.from_mesh(temp_mesh)
            eval_obj.to_mesh_clear()
            edges = [e for e in bm.edges if e.is_boundary] if len(bm.faces) > 0 else list(bm.edges)
            if edges:
                chains = []
                for s_idx, comp in enumerate(xloft_find_edge_components(edges)):
                    verts, is_closed = xloft_order_chain(comp)
                    if verts is None:
                        bm.free()
                        return None, "Curve chain cannot have branches."
                    chains.append({
                        'coords': [obj.matrix_world @ v.co for v in verts],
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
        if (s_idx < len(flags) and flags[s_idx]) or (sel_idx is not None and s_idx not in sel_idx):
            continue
        is_closed = sp.use_cyclic_u
        if sp.type == 'BEZIER':
            bps, res, pts_local = sp.bezier_points, max(1, sp.resolution_u), []
            if len(bps) < 2:
                continue
            seg_count = len(bps) if is_closed else len(bps) - 1
            for i in range(seg_count):
                bp0, bp1 = bps[i], bps[(i + 1) % len(bps)]
                seg_pts = interpolate_bezier(bp0.co, bp0.handle_right, bp1.handle_left, bp1.co, res + 1)
                pts_local.extend(seg_pts[:-1] if (i < seg_count - 1 or is_closed) else seg_pts)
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
    return (chains, None) if chains else (None, "No valid splines found in Curve.")


def xloft_extract_chains_from_selection(context):
    if context.mode == 'EDIT_MESH':
        act = context.active_object
        objs = [o for o in context.objects_in_mode if o.type == 'MESH']
        if len(objs) == 2 and act in objs:
            objs = [[o for o in objs if o != act][0], act]
        all_c = []
        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            se = [e for e in bm.edges if e.select]
            if not se:
                continue
            ch, err = xloft_extract_chains_from_mesh_bm(bm, obj, se)
            if err:
                return None, err
            all_c.extend(ch)
        if not all_c or len(all_c) > 2:
            return None, f"Select 1 or 2 continuous edge chains (found {len(all_c)})."
        return all_c, None

    if context.mode == 'EDIT_CURVE':
        act = context.active_object
        objs = [o for o in context.objects_in_mode if o.type == 'CURVE']
        if len(objs) == 2 and act in objs:
            objs = [[o for o in objs if o != act][0], act]
        all_c = []
        for obj in objs:
            ch, err = xloft_extract_chains_from_curve_obj(context, obj, selected_only=True)
            if not err and ch:
                all_c.extend(ch)
        if not all_c or len(all_c) > 2:
            return None, f"Select 1 or 2 splines (found {len(all_c)})."
        return all_c, None

    if context.mode == 'OBJECT':
        act = context.active_object
        valid = [o for o in context.selected_objects if o.type in {'MESH', 'CURVE'} and not o.coons_is_loft_surface]
        if not valid:
            valid = [o for o in context.selected_objects if o.type in {'MESH', 'CURVE'}]
        if not valid or len(valid) > 2:
            return None, "Select 1 or 2 Mesh/Curve objects (non-active = 1st, active = 2nd)."
        ordered = [[o for o in valid if o != act][0], act] if (len(valid) == 2 and act in valid) else valid
        all_c = []
        for obj in ordered:
            if obj.type == 'MESH':
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                edges = [e for e in bm.edges if e.is_boundary] if len(bm.faces) > 0 else list(bm.edges)
                if not edges:
                    bm.free()
                    return None, f"Mesh '{obj.name}' has no valid edges."
                ch, err = xloft_extract_chains_from_mesh_bm(bm, obj, edges)
                bm.free()
                if err:
                    return None, err
                all_c.extend(ch)
            else:
                ch, err = xloft_extract_chains_from_curve_obj(context, obj, selected_only=False)
                if err:
                    return None, err
                sp_sel = _xloft_sel_part(obj)
                if sp_sel >= 0 and len(ch) > 1:
                    picked = [c for c in ch if c['spline_index'] == sp_sel]
                    if picked:
                        ch = picked
                all_c.extend(ch)
        if not all_c or len(all_c) > 2:
            return None, f"Found {len(all_c)} chains. Max 2 at once."
        return all_c, None

    return None, "Switch to Object Mode or Edit Mode."


def xloft_get_item_world_coords(context, item):
    obj = bpy.data.objects.get(item.obj_name)
    if obj is not None:
        if obj.type == 'MESH' and item.obj_type == 'MESH' and item.vert_indices_str:
            try:
                idxs = [int(x) for x in item.vert_indices_str.split(",") if x]
                if idxs and max(idxs) < len(obj.data.vertices):
                    return [obj.matrix_world @ obj.data.vertices[i].co for i in idxs]
            except Exception:
                pass
        elif obj.type == 'CURVE' and item.obj_type == 'CURVE':
            ch, err = xloft_extract_chains_from_curve_obj(context, obj, selected_only=False)
            if not err and ch:
                for c in ch:
                    if c['spline_index'] == item.spline_index:
                        return c['coords']
                if 0 <= item.spline_index < len(ch):
                    return ch[item.spline_index]['coords']
    return [Vector(c) for c in json.loads(item.coords_json)]


def xloft_compute_arc_params(pts, is_closed=False):
    work = list(pts) + ([pts[0]] if is_closed else [])
    lengths, total = [0.0], 0.0
    for i in range(len(work) - 1):
        total += (work[i + 1] - work[i]).length
        lengths.append(total)
    if total < 1e-8:
        return [i / max(1, len(work) - 1) for i in range(len(work))]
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
            return work[i].lerp(work[i + 1], (t - t0) / span if span > 1e-8 else 0.0)
    return work[-1].copy()


def xloft_slice_polyline(pts, params, t_start, t_end):
    if t_end < t_start:
        t_start, t_end = t_end, t_start
    res = [xloft_sample_pts(pts, params, t_start, False)]
    for p, t in zip(pts, params):
        if t_start + 1e-5 < t < t_end - 1e-5:
            res.append(p.copy())
    res.append(xloft_sample_pts(pts, params, t_end, False))
    return res


def xloft_closest_u_and_dist(pts, params, query_pt, is_closed=False):
    work = list(pts) + ([pts[0]] if is_closed else [])
    best_d2, best_u = float('inf'), 0.0
    for i in range(len(work) - 1):
        a, b = work[i], work[i + 1]
        ab = b - a
        s = 0.0 if ab.length_squared < 1e-12 else max(0.0, min(1.0, (query_pt - a).dot(ab) / ab.length_squared))
        d2 = (query_pt - (a + ab * s)).length_squared
        if d2 < best_d2:
            best_d2, best_u = d2, params[i] + s * (params[i + 1] - params[i])
    return best_u, math.sqrt(best_d2)


def xloft_rotate_closed(pts, verts, idx):
    return pts[idx:] + pts[:idx], verts[idx:] + verts[:idx]


def xloft_reverse_closed(pts, verts):
    return [pts[0]] + list(reversed(pts[1:])), [verts[0]] + list(reversed(verts[1:]))


def xloft_should_rev_quarters(pts_a, ca, pts_b, cb):
    ta, tb = xloft_compute_arc_params(pts_a, ca), xloft_compute_arc_params(pts_b, cb)
    pa25, pa75 = xloft_sample_pts(pts_a, ta, 0.25, ca), xloft_sample_pts(pts_a, ta, 0.75, ca)
    pb25, pb75 = xloft_sample_pts(pts_b, tb, 0.25, cb), xloft_sample_pts(pts_b, tb, 0.75, cb)
    return ((pa25 - pb75).length + (pa75 - pb25).length) < ((pa25 - pb25).length + (pa75 - pb75).length)


def xloft_align_pair(pts_a, verts_a, ca, pts_b, verts_b, cb):
    pa, va, pb, vb = list(pts_a), list(verts_a), list(pts_b), list(verts_b)
    if ca and cb:
        idx = min(range(len(pb)), key=lambda i: (pb[i] - pa[0]).length_squared)
        pb, vb = xloft_rotate_closed(pb, vb, idx)
        if xloft_should_rev_quarters(pa, True, pb, True):
            pb, vb = xloft_reverse_closed(pb, vb)
    elif ca and not cb:
        idx = min(range(len(pa)), key=lambda i: (pa[i] - (pb[0] + pb[-1]) * 0.5).length_squared)
        pa, va = xloft_rotate_closed(pa, va, idx)
        if xloft_should_rev_quarters(pa, True, pb, False):
            pa, va = xloft_reverse_closed(pa, va)
    elif not ca and cb:
        idx = min(range(len(pb)), key=lambda i: (pb[i] - (pa[0] + pa[-1]) * 0.5).length_squared)
        pb, vb = xloft_rotate_closed(pb, vb, idx)
        if xloft_should_rev_quarters(pa, False, pb, True):
            pb, vb = xloft_reverse_closed(pb, vb)
    else:
        if ((pa[0] - pb[-1]).length + (pa[-1] - pb[0]).length) < ((pa[0] - pb[0]).length + (pa[-1] - pb[-1]).length):
            pb.reverse()
            vb.reverse()
    return pa, va, pb, vb


def xloft_smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def xloft_eval_rails(rail_entries, u, v, is_closed_seg):
    if not rail_entries:
        return Vector((0.0, 0.0, 0.0))
    samples = []
    for r in rail_entries:
        rp, rpar = r['pts'], r['params']
        delta = xloft_sample_pts(rp, rpar, v, False) - rp[0].lerp(rp[-1], v)
        if is_closed_seg:
            diff = r['u_b'] - r['u_a']
            if diff > 0.5:
                diff -= 1.0
            elif diff < -0.5:
                diff += 1.0
            uk = (r['u_a'] + v * diff) % 1.0
        else:
            uk = (1.0 - v) * r['u_a'] + v * r['u_b']
        samples.append((uk, delta))
    samples.sort(key=lambda item: item[0])

    if is_closed_seg:
        if len(samples) == 1:
            uk, dk = samples[0]
            return dk * (0.5 * (1.0 + math.cos(2.0 * math.pi * (u - uk))))
        wrapped = [(samples[-1][0] - 1.0, samples[-1][1])] + samples + [(samples[0][0] + 1.0, samples[0][1])]
        for i in range(len(wrapped) - 1):
            u0, d0 = wrapped[i]
            u1, d1 = wrapped[i + 1]
            if u0 <= u <= u1:
                span = u1 - u0
                return d0.lerp(d1, (u - u0) / span if span > 1e-8 else 0.0)
        return Vector((0.0, 0.0, 0.0))

    anchors = [(0.0, Vector((0.0, 0.0, 0.0)))] if samples[0][0] > 0.05 else [(0.0, samples[0][1])]
    for uk, dk in samples:
        if abs(uk - anchors[-1][0]) > 1e-5:
            anchors.append((uk, dk))
        else:
            anchors[-1] = (uk, (anchors[-1][1] + dk) * 0.5)
    if samples[-1][0] < 0.95:
        anchors.append((1.0, Vector((0.0, 0.0, 0.0))))
    elif abs(1.0 - anchors[-1][0]) > 1e-5:
        anchors.append((1.0, samples[-1][1]))
    else:
        anchors[-1] = (1.0, samples[-1][1])

    use_ss = not (len(samples) == 2 and samples[0][0] <= 0.05 and samples[-1][0] >= 0.95)
    for i in range(len(anchors) - 1):
        u0, d0 = anchors[i]
        u1, d1 = anchors[i + 1]
        if u0 <= u <= u1:
            span = u1 - u0
            t = (u - u0) / span if span > 1e-8 else 0.0
            return d0.lerp(d1, xloft_smoothstep(t) if use_ss else t)
    return Vector((0.0, 0.0, 0.0))


def xloft_stitch_rows(bm, row1, t1, row2, t2):
    faces, l1, l2, i, j = [], len(row1), len(row2), 0, 0
    while i < l1 - 1 or j < l2 - 1:
        if i == l1 - 1:
            tri = (row1[i], row2[j], row2[j + 1])
            j += 1
        elif j == l2 - 1:
            tri = (row1[i], row2[j], row1[i + 1])
            i += 1
        else:
            di, dj = abs(t1[i + 1] - t2[j]), abs(t1[i] - t2[j + 1])
            if abs(di - dj) < 1e-4:
                adv_i = (row1[i + 1].co - row2[j].co).length <= (row1[i].co - row2[j + 1].co).length
            else:
                adv_i = di <= dj
            if adv_i:
                tri = (row1[i], row2[j], row1[i + 1])
                i += 1
            else:
                tri = (row1[i], row2[j], row2[j + 1])
                j += 1
        if len(set(tri)) == 3 and bm.faces.get(tri) is None:
            try:
                faces.append(bm.faces.new(tri))
            except ValueError:
                pass
    return faces


def xloft_renumber(collection, prefix):
    for idx, item in enumerate(collection):
        item.name = f"{prefix}{idx + 1}"


# ==============================================================================
# 6. X-LOFT DATA STRUCTURES (PROPERTY GROUPS & UILISTS)
# ==============================================================================
class COONS_PG_loft_profile(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Name", default="P1")
    obj_name: bpy.props.StringProperty(name="Object", default="")
    obj_type: bpy.props.StringProperty(name="Type", default="MESH")
    spline_index: bpy.props.IntProperty(name="Spline Index", default=0)
    vert_indices_str: bpy.props.StringProperty(name="Indices", default="")
    coords_json: bpy.props.StringProperty(name="Coords", default="[]")
    is_closed: bpy.props.BoolProperty(name="Closed", default=False)
    vert_count: bpy.props.IntProperty(name="Verts", default=0)


class COONS_PG_loft_rail(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Name", default="R1")
    obj_name: bpy.props.StringProperty(name="Object", default="")
    obj_type: bpy.props.StringProperty(name="Type", default="MESH")
    spline_index: bpy.props.IntProperty(name="Spline Index", default=0)
    vert_indices_str: bpy.props.StringProperty(name="Indices", default="")
    coords_json: bpy.props.StringProperty(name="Coords", default="[]")
    is_closed: bpy.props.BoolProperty(name="Closed", default=False)
    vert_count: bpy.props.IntProperty(name="Verts", default=0)
    profile_a: bpy.props.IntProperty(name="P1", default=1, min=1)
    profile_b: bpy.props.IntProperty(name="P2", default=2, min=1)


class COONS_UL_loft_profiles(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.label(text=item.name, icon='OUTLINER_OB_CURVE' if item.obj_type == 'CURVE' else 'EDGESEL')
            row.label(text=item.obj_name)
            row.label(text=f"{item.vert_count} v")


class COONS_UL_loft_rails(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.label(text=item.name, icon='OUTLINER_OB_CURVE' if item.obj_type == 'CURVE' else 'CURVE_PATH')
            row.label(text=f"P{item.profile_a} - P{item.profile_b}")
            row.label(text=f"{item.vert_count} v")


# ==============================================================================
# 7. OPERATORS: MESH PATCH & PRESETS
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
# 8. OPERATORS: NATIVE NURBS CAD SURFACES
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
# 9. OPERATORS: X-LOFT (PROFILES, RAILS & GENERATE SURFACE)
# ==============================================================================
class COONS_OT_loft_add_profile(bpy.types.Operator):
    bl_idname = "coons_studio.loft_add_profile"
    bl_label = "Add Profile"
    bl_description = "Adds selected curve(s) or edge chain(s) as Loft Profile(s)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        chains, err = xloft_extract_chains_from_selection(context)
        if err:
            self.report({'WARNING'}, err)
            return {'CANCELLED'}
        profiles = context.scene.coons_loft_profiles
        for ch in chains:
            it = profiles.add()
            it.obj_name, it.obj_type, it.spline_index = ch['obj_name'], ch['obj_type'], ch['spline_index']
            it.vert_indices_str = ",".join(str(i) for i in ch['indices'])
            it.coords_json = json.dumps([[v.x, v.y, v.z] for v in ch['coords']])
            it.is_closed, it.vert_count = ch['is_closed'], len(ch['coords'])
        xloft_renumber(profiles, "P")
        context.scene.coons_loft_profiles_index = len(profiles) - 1
        return {'FINISHED'}


class COONS_OT_loft_delete_profile(bpy.types.Operator):
    bl_idname = "coons_studio.loft_delete_profile"
    bl_label = "Delete Profile"
    bl_description = "Deletes the selected Loft Profile"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.coons_loft_profiles) > 0

    def execute(self, context):
        sc = context.scene
        profs, idx = sc.coons_loft_profiles, sc.coons_loft_profiles_index
        if 0 <= idx < len(profs):
            profs.remove(idx)
            xloft_renumber(profs, "P")
            sc.coons_loft_profiles_index = min(max(0, idx - 1), max(0, len(profs) - 1))
        return {'FINISHED'}


class COONS_OT_loft_move_profile(bpy.types.Operator):
    bl_idname = "coons_studio.loft_move_profile"
    bl_label = "Move Profile"
    bl_description = "Moves the active Loft Profile up or down"
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.EnumProperty(items=[('UP', "Up", ""), ('DOWN', "Down", "")])

    @classmethod
    def poll(cls, context):
        return len(context.scene.coons_loft_profiles) > 1

    def execute(self, context):
        sc = context.scene
        profs, idx = sc.coons_loft_profiles, sc.coons_loft_profiles_index
        new_idx = idx - 1 if self.direction == 'UP' else idx + 1
        if 0 <= new_idx < len(profs):
            profs.move(idx, new_idx)
            xloft_renumber(profs, "P")
            sc.coons_loft_profiles_index = new_idx
        return {'FINISHED'}


class COONS_OT_loft_clear_profiles(bpy.types.Operator):
    bl_idname = "coons_studio.loft_clear_profiles"
    bl_label = "Clear Profiles"
    bl_description = "Clears all stored Loft Profiles"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.coons_loft_profiles) > 0

    def execute(self, context):
        context.scene.coons_loft_profiles.clear()
        context.scene.coons_loft_profiles_index = 0
        return {'FINISHED'}


class COONS_OT_loft_add_rail(bpy.types.Operator):
    bl_idname = "coons_studio.loft_add_rail"
    bl_label = "Add Rail"
    bl_description = "Adds selected open curve(s) or edge chain(s) as Loft Rail(s)"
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
        sc = context.scene
        rails, profiles = sc.coons_loft_rails, sc.coons_loft_profiles
        p_data = []
        if len(profiles) >= 2:
            for p in profiles:
                pts = xloft_get_item_world_coords(context, p)
                p_data.append((pts, xloft_compute_arc_params(pts, p.is_closed), p.is_closed))
        for ch in chains:
            coords = ch['coords']
            it = rails.add()
            it.obj_name, it.obj_type, it.spline_index = ch['obj_name'], ch['obj_type'], ch['spline_index']
            it.vert_indices_str = ",".join(str(i) for i in ch['indices'])
            it.coords_json = json.dumps([[v.x, v.y, v.z] for v in coords])
            it.is_closed, it.vert_count = False, len(coords)
            if len(p_data) >= 2:
                ba = min(range(len(p_data)), key=lambda i: xloft_closest_u_and_dist(*p_data[i][:2], coords[0], p_data[i][2])[1])
                bb = min(range(len(p_data)), key=lambda i: xloft_closest_u_and_dist(*p_data[i][:2], coords[-1], p_data[i][2])[1])
                if ba != bb:
                    it.profile_a, it.profile_b = min(ba, bb) + 1, max(ba, bb) + 1
                else:
                    it.profile_a, it.profile_b = max(1, len(profiles) - 1), len(profiles)
            else:
                it.profile_a, it.profile_b = 1, 2
        xloft_renumber(rails, "R")
        sc.coons_loft_rails_index = len(rails) - 1
        return {'FINISHED'}


class COONS_OT_loft_delete_rail(bpy.types.Operator):
    bl_idname = "coons_studio.loft_delete_rail"
    bl_label = "Delete Rail"
    bl_description = "Deletes the selected Loft Rail"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.coons_loft_rails) > 0

    def execute(self, context):
        sc = context.scene
        rails, idx = sc.coons_loft_rails, sc.coons_loft_rails_index
        if 0 <= idx < len(rails):
            rails.remove(idx)
            xloft_renumber(rails, "R")
            sc.coons_loft_rails_index = min(max(0, idx - 1), max(0, len(rails) - 1))
        return {'FINISHED'}


class COONS_OT_loft_clear_rails(bpy.types.Operator):
    bl_idname = "coons_studio.loft_clear_rails"
    bl_label = "Clear Rails"
    bl_description = "Clears all stored Loft Rails"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.coons_loft_rails) > 0

    def execute(self, context):
        context.scene.coons_loft_rails.clear()
        context.scene.coons_loft_rails_index = 0
        return {'FINISHED'}


class COONS_OT_loft_generate(bpy.types.Operator):
    bl_idname = "coons_studio.loft_generate"
    bl_label = "Generate Surface"
    bl_description = "Generates a Loft mesh surface across the stored Profiles guided by Rails"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.scene.coons_loft_profiles) >= 2

    def execute(self, context):
        sc = context.scene
        profiles, rails = sc.coons_loft_profiles, sc.coons_loft_rails
        n_p = len(profiles)
        if n_p < 2:
            self.report({'WARNING'}, "Store at least 2 Profiles first.")
            return {'CANCELLED'}

        raw_pts, closed_flags = [], []
        for p_item in profiles:
            pts = xloft_get_item_world_coords(context, p_item)
            if len(pts) < 2:
                self.report({'WARNING'}, f"{p_item.name} has fewer than 2 vertices.")
                return {'CANCELLED'}
            raw_pts.append(pts)
            closed_flags.append(p_item.is_closed)

        bm = bmesh.new()
        prof_bmv = [[bm.verts.new(co) for co in pts] for pts in raw_pts]
        seg_data = []
        for seg_idx in range(n_p - 1):
            bpa = raw_pts[0] if seg_idx == 0 else seg_data[-1]['pts_b']
            bva = prof_bmv[0] if seg_idx == 0 else seg_data[-1]['verts_b']
            ca, cb = closed_flags[seg_idx], closed_flags[seg_idx + 1]
            pa, va, pb, vb = xloft_align_pair(bpa, bva, ca, raw_pts[seg_idx + 1], prof_bmv[seg_idx + 1], cb)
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

        segment_rails = [[] for _ in range(n_p - 1)]
        for r_item in rails:
            pa, pb = r_item.profile_a, r_item.profile_b
            if pa == pb or pa < 1 or pb < 1 or pa > n_p or pb > n_p:
                continue
            ia, ib = min(pa, pb) - 1, max(pa, pb) - 1
            r_pts = xloft_get_item_world_coords(context, r_item)
            if len(r_pts) < 2:
                continue
            s_seg, e_seg = seg_data[ia], seg_data[ib - 1]
            d_same = (
                xloft_closest_u_and_dist(s_seg['pts_a'], s_seg['t_a'], r_pts[0], s_seg['closed_a'])[1]
                + xloft_closest_u_and_dist(e_seg['pts_b'], e_seg['t_b'], r_pts[-1], e_seg['closed_b'])[1]
            )
            d_rev = (
                xloft_closest_u_and_dist(s_seg['pts_a'], s_seg['t_a'], r_pts[-1], s_seg['closed_a'])[1]
                + xloft_closest_u_and_dist(e_seg['pts_b'], e_seg['t_b'], r_pts[0], e_seg['closed_b'])[1]
            )
            if d_rev < d_same:
                r_pts = list(reversed(r_pts))
            r_params = xloft_compute_arc_params(r_pts, False)
            if ib - ia == 1:
                ua, _ = xloft_closest_u_and_dist(s_seg['pts_a'], s_seg['t_a'], r_pts[0], s_seg['closed_a'])
                ub, _ = xloft_closest_u_and_dist(s_seg['pts_b'], s_seg['t_b'], r_pts[-1], s_seg['closed_b'])
                segment_rails[ia].append({'pts': r_pts, 'params': r_params, 'u_a': ua, 'u_b': ub})
            else:
                split_t = [0.0]
                for mid_idx in range(ia + 1, ib):
                    mseg = seg_data[mid_idx]
                    bt, bd, steps = 0.5, float('inf'), max(20, len(r_pts) * 2)
                    for s in range(1, steps):
                        tc = s / steps
                        _, dc = xloft_closest_u_and_dist(
                            mseg['pts_a'],
                            mseg['t_a'],
                            xloft_sample_pts(r_pts, r_params, tc, False),
                            mseg['closed_a'],
                        )
                        if dc < bd:
                            bd, bt = dc, tc
                    split_t.append(max(split_t[-1] + 1e-4, min(0.999, bt)))
                split_t.append(1.0)
                for off in range(ib - ia):
                    si = ia + off
                    cseg = seg_data[si]
                    sp = xloft_slice_polyline(r_pts, r_params, split_t[off], split_t[off + 1])
                    spar = xloft_compute_arc_params(sp, False)
                    ua, _ = xloft_closest_u_and_dist(cseg['pts_a'], cseg['t_a'], sp[0], cseg['closed_a'])
                    ub, _ = xloft_closest_u_and_dist(cseg['pts_b'], cseg['t_b'], sp[-1], cseg['closed_b'])
                    segment_rails[si].append({'pts': sp, 'params': spar, 'u_a': ua, 'u_b': ub})

        cuts_v = sc.coons_loft_cuts_v
        smooth_iters = sc.coons_loft_smooth
        tri_to_quad = sc.coons_loft_tri_to_quad

        created_faces, free_interior = [], []
        for seg_idx, sd in enumerate(seg_data):
            pts_a, pts_b, t_a, t_b = sd['pts_a'], sd['pts_b'], sd['t_a'], sd['t_b']
            va, vb, ca, cb, cs = sd['verts_a'], sd['verts_b'], sd['closed_a'], sd['closed_b'], sd['is_closed_seg']
            rh = segment_rails[seg_idx]
            cols = max(len(pts_a), len(pts_b), 4 if cs else 2)
            u_vals = [j / cols for j in range(cols)] if cs else [j / (cols - 1) for j in range(cols)]
            grid_rows = []
            for r in range(1, cuts_v):
                vp = r / cuts_v
                row, ru_list = [], []
                for rr in rh:
                    if cs:
                        df = rr['u_b'] - rr['u_a']
                        if df > 0.5:
                            df -= 1.0
                        elif df < -0.5:
                            df += 1.0
                        ru_list.append((rr['u_a'] + vp * df) % 1.0)
                    else:
                        ru_list.append((1.0 - vp) * rr['u_a'] + vp * rr['u_b'])
                col_tol = 0.6 / max(1, cols - 1)
                for u in u_vals:
                    nv = bm.verts.new(
                        xloft_sample_pts(pts_a, t_a, u, ca).lerp(xloft_sample_pts(pts_b, t_b, u, cb), vp)
                        + xloft_eval_rails(rh, u, vp, cs)
                    )
                    row.append(nv)
                    if not any((min(abs(u - ru), 1.0 - abs(u - ru)) if cs else abs(u - ru)) <= col_tol for ru in ru_list):
                        free_interior.append(nv)
                grid_rows.append(row)
            raw_w = va + ([va[0]] if ca else [])
            rbw_w = vb + ([vb[0]] if cb else [])
            tg = u_vals + ([1.0] if cs else [])
            if not grid_rows:
                created_faces.extend(xloft_stitch_rows(bm, raw_w, t_a, rbw_w, t_b))
            else:
                fr = grid_rows[0] + ([grid_rows[0][0]] if cs else [])
                created_faces.extend(xloft_stitch_rows(bm, raw_w, t_a, fr, tg))
                for r in range(len(grid_rows) - 1):
                    r1, r2 = grid_rows[r], grid_rows[r + 1]
                    for c in range(cols if cs else cols - 1):
                        try:
                            created_faces.append(bm.faces.new((r1[c], r2[c], r2[(c + 1) % cols], r1[(c + 1) % cols])))
                        except ValueError:
                            pass
                lr = grid_rows[-1] + ([grid_rows[-1][0]] if cs else [])
                created_faces.extend(xloft_stitch_rows(bm, lr, tg, rbw_w, t_b))

        if smooth_iters > 0 and free_interior:
            bm.verts.ensure_lookup_table()
            for _ in range(smooth_iters):
                npos = {}
                for v in free_interior:
                    nb = [e.other_vert(v).co for e in v.link_edges]
                    if nb:
                        npos[v] = v.co.lerp(sum(nb, Vector((0.0, 0.0, 0.0))) / len(nb), 0.5)
                for v, p in npos.items():
                    v.co = p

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

        name = BlenderObjectFactory.get_unique_name("Loft_Surface")
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        me.update()

        ob = bpy.data.objects.new(name, me)
        ob.coons_is_loft_surface = True
        col = BlenderObjectFactory.get_collection(context)
        col.objects.link(ob)

        if context.mode == 'OBJECT':
            for o in context.selected_objects:
                o.select_set(False)
            ob.select_set(True)
            context.view_layer.objects.active = ob

        self.report({'INFO'}, f"Loft '{ob.name}' created in '{BlenderObjectFactory.COLLECTION_NAME}'.")
        return {'FINISHED'}


# ==============================================================================
# 10. OPERATORS: UTILITIES (SIMPLIFY/SUBDIVIDE, REPAIR MESH, NURBS PATH)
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
# 11. UI PANELS (UNIFIED UNDER "Coons & NURBS", 100% ENGLISH)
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
    bl_label = "X-Loft (Profiles & Rails)"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        sc = context.scene

        box_p = layout.box()
        box_p.label(text="Profiles (P1, P2, ...)", icon='OUTLINER_OB_CURVE')
        row = box_p.row()
        row.template_list("COONS_UL_loft_profiles", "", sc, "coons_loft_profiles", sc, "coons_loft_profiles_index", rows=3)
        col_b = row.column(align=True)
        col_b.operator("coons_studio.loft_add_profile", text="", icon='ADD')
        col_b.operator("coons_studio.loft_delete_profile", text="", icon='REMOVE')
        col_b.separator()
        col_b.operator("coons_studio.loft_move_profile", text="", icon='TRIA_UP').direction = 'UP'
        col_b.operator("coons_studio.loft_move_profile", text="", icon='TRIA_DOWN').direction = 'DOWN'
        col_b.separator()
        col_b.operator("coons_studio.loft_clear_profiles", text="", icon='TRASH')
        rp = box_p.row(align=True)
        rp.operator("coons_studio.loft_add_profile", text="Add Profile", icon='ADD')
        rp.operator("coons_studio.loft_delete_profile", text="Delete Profile", icon='REMOVE')

        box_r = layout.box()
        box_r.label(text="Rails (R1, R2, ...)", icon='CURVE_PATH')
        row_r = box_r.row()
        row_r.template_list("COONS_UL_loft_rails", "", sc, "coons_loft_rails", sc, "coons_loft_rails_index", rows=3)
        col_rb = row_r.column(align=True)
        col_rb.operator("coons_studio.loft_add_rail", text="", icon='ADD')
        col_rb.operator("coons_studio.loft_delete_rail", text="", icon='REMOVE')
        col_rb.separator()
        col_rb.operator("coons_studio.loft_clear_rails", text="", icon='TRASH')
        rr = box_r.row(align=True)
        rr.operator("coons_studio.loft_add_rail", text="Add Rail", icon='ADD')
        rr.operator("coons_studio.loft_delete_rail", text="Delete Rail", icon='REMOVE')

        if 0 <= sc.coons_loft_rails_index < len(sc.coons_loft_rails):
            ar = sc.coons_loft_rails[sc.coons_loft_rails_index]
            sub = box_r.box()
            sub.label(text=f"Rail Settings: {ar.name}", icon='PREFERENCES')
            ri = sub.row(align=True)
            ri.prop(ar, "profile_a", text="P1")
            ri.prop(ar, "profile_b", text="P2")
            np_, pa, pb = len(sc.coons_loft_profiles), ar.profile_a, ar.profile_b
            if pa == pb or pa > np_ or pb > np_:
                sub.label(text="Invalid profile range!", icon='ERROR')
            else:
                sub.label(text=f"Connects: P{pa} <-> P{pb}", icon='LINKED')

        box_s = layout.box()
        box_s.label(text="Surface Settings", icon='MOD_SUBSURF')
        box_s.prop(sc, "coons_loft_cuts_v")
        box_s.prop(sc, "coons_loft_smooth")
        box_s.prop(sc, "coons_loft_tri_to_quad")

        cg = layout.column()
        cg.scale_y = 1.35
        cg.operator("coons_studio.loft_generate", text="Generate Surface", icon='SURFACE_DATA')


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
# 12. REGISTRATION
# ==============================================================================
CLASSES = (
    COONS_PG_loft_profile,
    COONS_PG_loft_rail,
    COONS_UL_loft_profiles,
    COONS_UL_loft_rails,
    COONS_OT_preset_all_around,
    COONS_OT_preset_default,
    COONS_OT_mesh_patch,
    COONS_OT_nurbs_patch,
    COONS_OT_nurbs_apply_resolution,
    COONS_OT_nurbs_to_mesh,
    COONS_OT_loft_add_profile,
    COONS_OT_loft_delete_profile,
    COONS_OT_loft_move_profile,
    COONS_OT_loft_clear_profiles,
    COONS_OT_loft_add_rail,
    COONS_OT_loft_delete_rail,
    COONS_OT_loft_clear_rails,
    COONS_OT_loft_generate,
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

    bpy.types.Object.coons_is_loft_surface = bpy.props.BoolProperty(default=False)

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

    # X-Loft scene properties
    bpy.types.Scene.coons_loft_profiles = bpy.props.CollectionProperty(type=COONS_PG_loft_profile)
    bpy.types.Scene.coons_loft_profiles_index = bpy.props.IntProperty(default=0)
    bpy.types.Scene.coons_loft_rails = bpy.props.CollectionProperty(type=COONS_PG_loft_rail)
    bpy.types.Scene.coons_loft_rails_index = bpy.props.IntProperty(default=0)
    bpy.types.Scene.coons_loft_cuts_v = bpy.props.IntProperty(name="V Segments", default=10, min=1, max=64)
    bpy.types.Scene.coons_loft_smooth = bpy.props.IntProperty(name="Interior Smooth", default=4, min=0, max=50)
    bpy.types.Scene.coons_loft_tri_to_quad = bpy.props.BoolProperty(name="Tris to Quads", default=True)


def unregister():
    scene_props = (
        "coons_loft_tri_to_quad",
        "coons_loft_smooth",
        "coons_loft_cuts_v",
        "coons_loft_rails_index",
        "coons_loft_rails",
        "coons_loft_profiles_index",
        "coons_loft_profiles",
        "coons_nurbs_keep_original",
        "coons_nurbs_res_v",
        "coons_nurbs_res_u",
        "coons_nurbs_sample_v",
        "coons_nurbs_sample_u",
        "coons_nurbs_deg_v",
        "coons_nurbs_deg_u",
        "coons_nurbs_fit_mode",
        "coons_poly_deg",
        "coons_max_pts",
        "coons_solver_iters",
        "coons_max_sides",
        "coons_res_v",
        "coons_res_u",
        "coons_edge_eq",
        "coons_surf_eq",
    )
    for prop in scene_props:
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)

    if hasattr(bpy.types.Object, "coons_is_loft_surface"):
        delattr(bpy.types.Object, "coons_is_loft_surface")

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
