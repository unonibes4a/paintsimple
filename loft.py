bl_info = {
    "name": "Coons Auto Multi-Equation + Loft/Rails (Giovanni)",
    "author": "Giovanni Rodríguez Díaz / Assistant",
    "version": (5, 4),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Coons Auto",
    "description": "2 to N-sided Coons/Solver patches, Advanced Loft with rails, line simplify/subdivide, mesh repair, and NURBS Path generator.",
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

COONS_STORED_PATH_POINTS = []


# ==============================================================================
# CONTROL POINT EXTRACTION (OPEN AND CLOSED)
# ==============================================================================
def ordenar_cadena(verts, edges):
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    if not adj:
        return verts, False

    extremos = [v for v in adj if len(adj[v]) == 1]
    inicio = extremos[0] if extremos else next(iter(adj))

    visitados = {inicio}
    orden = [inicio]
    actual = inicio

    while True:
        candidatos = [n for n in adj[actual] if n not in visitados]
        if not candidatos:
            break
        siguiente = min(candidatos, key=lambda n: (verts[n] - verts[actual]).length)
        orden.append(siguiente)
        visitados.add(siguiente)
        actual = siguiente

    es_cerrada = (len(orden) >= 3) and (orden[0] in adj[orden[-1]])
    return [verts[i] for i in orden], es_cerrada


def obtener_puntos_reales(obj):
    mat = obj.matrix_world
    puntos = []
    es_cerrada = False

    if obj.type == 'CURVE':
        for spline in obj.data.splines:
            es_cerrada = bool(spline.use_cyclic_u)
            if spline.type == 'BEZIER':
                puntos = [mat @ p.co for p in spline.bezier_points]
            else:
                puntos = [mat @ p.co.to_3d() for p in spline.points]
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
            puntos, es_cerrada = ordenar_cadena(verts, edges)
        else:
            puntos = verts

    if not puntos or len(puntos) < 2:
        raise ValueError(f"Object '{obj.name}' does not have enough points (minimum 2).")

    return puntos, es_cerrada


def limitar_puntos(puntos, max_pts):
    if len(puntos) > max_pts:
        if NUMPY_OK:
            indices = np.linspace(0, len(puntos) - 1, max_pts, dtype=int)
        else:
            indices = [round(i * (len(puntos) - 1) / (max_pts - 1)) for i in range(max_pts)]
        return [puntos[i] for i in indices]
    return puntos


# ==============================================================================
# BOUNDARY CURVE EQUATIONS
# ==============================================================================
def interpolar_polinomico_exacto(puntos, target_n, grado=4):
    N = len(puntos)
    if N == 0:
        return []
    if N == 1:
        return [puntos[0].copy() for _ in range(target_n)]

    d_eff = min(max(1, grado), N - 1)
    if not NUMPY_OK or N == 2 or d_eff == 1:
        return [puntos[0].lerp(puntos[-1], i / (target_n - 1)) for i in range(target_n)]

    coords = np.array([[p.x, p.y, p.z] for p in puntos], dtype=float)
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
    res[0] = puntos[0].copy()
    res[-1] = puntos[-1].copy()
    return res


def interpolar_catmull_rom(puntos, target_n, alpha=0.5):
    M = len(puntos)
    if M == 0:
        return []
    if M == 1:
        return [puntos[0].copy() for _ in range(target_n)]
    if M == 2:
        return [puntos[0].lerp(puntos[-1], i / (target_n - 1)) for i in range(target_n)]

    ext = [puntos[0] * 2.0 - puntos[1]] + list(puntos) + [puntos[-1] * 2.0 - puntos[-2]]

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

    acum = [0.0]
    for i in range(M - 1):
        acum.append(acum[-1] + max((puntos[i + 1] - puntos[i]).length, 1e-5))
    total = acum[-1]

    res = []
    seg = 0
    for k in range(target_n):
        s = (k / (target_n - 1)) * total
        while seg < M - 2 and acum[seg + 1] < s:
            seg += 1
        seg_len = acum[seg + 1] - acum[seg]
        u = (s - acum[seg]) / seg_len if seg_len > 1e-8 else 0.0
        res.append(cr_seg(ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3], u))

    res[0] = puntos[0].copy()
    res[-1] = puntos[-1].copy()
    return res


def interpolar_spline_cubica(puntos, target_n):
    M = len(puntos)
    if M == 0:
        return []
    if M == 1:
        return [puntos[0].copy() for _ in range(target_n)]
    if M == 2 or not NUMPY_OK:
        return [puntos[0].lerp(puntos[-1], i / (target_n - 1)) for i in range(target_n)]

    coords = np.array([[p.x, p.y, p.z] for p in puntos], dtype=float)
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

    res[0] = puntos[0].copy()
    res[-1] = puntos[-1].copy()
    return res


def evaluar_borde(puntos, target_n, modo_borde, max_pts, grado):
    if modo_borde == 'CATMULL_ROM':
        return interpolar_catmull_rom(puntos, target_n)
    elif modo_borde == 'SPLINE_CUBICA':
        return interpolar_spline_cubica(puntos, target_n)
    else:
        pts_lim = limitar_puntos(puntos, max_pts)
        return interpolar_polinomico_exacto(pts_lim, target_n, grado=grado)


# ==============================================================================
# CLOSED LOOPS (2 CIRCLES / CLOSED PROFILES)
# ==============================================================================
def resamplear_lazo_cerrado(puntos, n):
    M = len(puntos)
    if M == 0:
        return []
    if M == 1:
        return [puntos[0].copy() for _ in range(n)]

    cerrada = puntos + [puntos[0]]
    acum = [0.0]
    for i in range(M):
        acum.append(acum[-1] + (cerrada[i + 1] - cerrada[i]).length)

    total = acum[-1]
    if total < 1e-8:
        return [puntos[0].copy() for _ in range(n)]

    res = []
    seg = 0
    for k in range(n):
        target = (k / n) * total
        while seg < M - 1 and acum[seg + 1] < target:
            seg += 1
        seg_len = acum[seg + 1] - acum[seg]
        t = (target - acum[seg]) / seg_len if seg_len > 1e-8 else 0.0
        res.append(cerrada[seg].lerp(cerrada[seg + 1], t))
    return res


def alinear_lazos_cerrados(loop1, loop2):
    nu = len(loop1)
    mejor_dist = None
    mejor_loop = loop2

    for base in (loop2, list(reversed(loop2))):
        for shift in range(nu):
            rotado = base[shift:] + base[:shift]
            dist = sum((loop1[i] - rotado[i]).length_squared for i in range(nu))
            if mejor_dist is None or dist < mejor_dist:
                mejor_dist = dist
                mejor_loop = rotado

    return mejor_loop


def alinear_curva_abierta(ref, curva):
    d_fwd = (ref[0] - curva[0]).length_squared + (ref[-1] - curva[-1]).length_squared
    d_bwd = (ref[0] - curva[-1]).length_squared + (ref[-1] - curva[0]).length_squared
    return list(curva) if d_fwd <= d_bwd else list(reversed(curva))


def construir_puente_cerrado(loop1, loop2, nv):
    nu = len(loop1)
    verts = []
    for i in range(nu):
        for j in range(nv):
            v = j / (nv - 1)
            verts.append(loop1[i].lerp(loop2[i], v))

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


def linea_recta(a, b, n):
    return [a.lerp(b, i / (n - 1)) for i in range(n)]


# ==============================================================================
# COONS / N-SIDED PATCHES (CLASSIC AND MULTI-EQUATION)
# ==============================================================================
def ordenar_lazo(curvas_puntos):
    N = len(curvas_puntos)
    if N < 2:
        raise ValueError("At least 2 curves are required.")

    def costo(orden, dirs):
        total = 0.0
        for k in range(N):
            a = orden[k]
            b = orden[(k + 1) % N]
            fin_a = curvas_puntos[a][-1] if dirs[k] else curvas_puntos[a][0]
            kb = (k + 1) % N
            ini_b = curvas_puntos[b][0] if dirs[kb] else curvas_puntos[b][-1]
            total += (fin_a - ini_b).length
        return total

    mejor = None
    if N <= 6:
        for perm in permutations(range(1, N)):
            orden = (0,) + perm
            for dirs in product((True, False), repeat=N):
                c = costo(orden, dirs)
                if mejor is None or c < mejor[0]:
                    mejor = (c, orden, dirs)
        _, orden, dirs = mejor
    else:
        orden = [0]
        dirs = [True]
        libres = set(range(1, N))
        actual_fin = curvas_puntos[0][-1]
        while libres:
            mejor_c = None
            for i in libres:
                for fwd in (True, False):
                    ini = curvas_puntos[i][0] if fwd else curvas_puntos[i][-1]
                    d = (actual_fin - ini).length
                    if mejor_c is None or d < mejor_c[0]:
                        mejor_c = (d, i, fwd)
            _, i, fwd = mejor_c
            orden.append(i)
            dirs.append(fwd)
            libres.remove(i)
            actual_fin = curvas_puntos[i][-1] if fwd else curvas_puntos[i][0]

    direcciones = {idx: ('forward' if d else 'backward') for idx, d in zip(orden, dirs)}
    return list(orden), direcciones


def coons_bilinear(bottom, top, left, right, nu, nv):
    P00 = bottom[0]
    P10 = bottom[-1]
    P01 = top[0]
    P11 = top[-1]
    verts = []
    for i in range(nu):
        u = i / (nu - 1)
        for j in range(nv):
            v = j / (nv - 1)
            Cb = bottom[i]
            Ct = top[i]
            Cl = left[j]
            Cr = right[j]
            bilinear = (1 - u) * (1 - v) * P00 + u * (1 - v) * P10 + (1 - u) * v * P01 + u * v * P11
            verts.append((1 - v) * Cb + v * Ct + (1 - u) * Cl + u * Cr - bilinear)

    faces = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            idx = i * nv + j
            faces.append([idx, idx + 1, idx + nv + 1, idx + nv])
    return verts, faces


def construir_quad(curvas_ordenadas, nu, nv):
    N = len(curvas_ordenadas)
    if N == 2:
        bottom = curvas_ordenadas[0]
        top = list(reversed(curvas_ordenadas[1]))
        left = linea_recta(bottom[0], top[0], nv)
        right = linea_recta(bottom[-1], top[-1], nv)
    elif N == 3:
        bottom = curvas_ordenadas[0]
        right = curvas_ordenadas[1]
        top = list(reversed(curvas_ordenadas[2]))
        left = linea_recta(bottom[0], top[0], nv)
    else:
        bottom = curvas_ordenadas[0]
        right = curvas_ordenadas[1]
        top = list(reversed(curvas_ordenadas[2]))
        left = list(reversed(curvas_ordenadas[3]))
    return coons_bilinear(bottom, top, left, right, nu, nv)


def construir_abanico(curvas_ordenadas, nu, nv):
    N = len(curvas_ordenadas)
    P = [c[0] for c in curvas_ordenadas]
    centro = Vector((0, 0, 0))
    for p in P:
        centro += p
    centro /= N

    all_verts = []
    all_faces = []
    for i in range(N):
        Pi = P[i]
        Pi1 = P[(i + 1) % N]
        bottom = curvas_ordenadas[i]
        right = linea_recta(Pi1, centro, nv)
        top = linea_recta(Pi, centro, nu)
        left = [Pi] * nv
        verts, faces = coons_bilinear(bottom, top, left, right, nu, nv)
        offset = len(all_verts)
        all_verts.extend(verts)
        all_faces.extend([[idx + offset for idx in f] for f in faces])
    return all_verts, all_faces


def construir_malla_nlados(curvas_ordenadas, nu, nv):
    N = len(curvas_ordenadas)

    esquinas = []
    for i in range(N):
        fin_prev = curvas_ordenadas[(i - 1) % N][-1]
        ini_curr = curvas_ordenadas[i][0]
        esquinas.append((fin_prev + ini_curr) * 0.5)

    perimetro = []
    for i in range(N):
        c = curvas_ordenadas[i]
        perimetro.append(esquinas[i])
        for k in range(1, nu - 1):
            perimetro.append(c[k])

    M = len(perimetro)
    centro = Vector((0.0, 0.0, 0.0))
    for p in perimetro:
        centro += p
    centro /= M

    verts = []
    rings = max(1, nv - 1)
    for j in range(rings):
        t = j / rings
        for k in range(M):
            verts.append(perimetro[k].lerp(centro, t))

    idx_centro = len(verts)
    verts.append(centro.copy())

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
        faces.append([last_ring + k, last_ring + k_next, idx_centro])

    return verts, faces


def aplicar_solver_superficie(verts, faces, modo, iteraciones):
    if modo == 'COONS_BILINEAL':
        return verts

    V = len(verts)
    adj = [set() for _ in range(V)]
    edge_count = defaultdict(int)

    for f in faces:
        L = len(f)
        for i in range(L):
            a = f[i]
            b = f[(i + 1) % L]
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
        for _ in range(iteraciones):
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

    if modo == 'LAPLACIANO':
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
            for _ in range(iteraciones):
                acc = np.zeros_like(coords)
                np.add.at(acc, eu, coords[ev])
                coords[I_arr] = acc[I_arr] / deg[I_arr, None]

    elif modo == 'BIARMONICO':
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

            for _ in range(iteraciones):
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


# ==============================================================================
# ADVANCED: LOFT & MULTI-RAIL SWEEP BY PROFILE RANGES
# ==============================================================================
def parallel_transport_frames(pts):
    M = len(pts)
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


def calcular_pivote_perfil(perfil, punto_riel):
    centro = sum(perfil, Vector((0.0, 0.0, 0.0))) / len(perfil)
    max_ext = max((p - centro).length for p in perfil)
    min_dist = min((p - punto_riel).length for p in perfil)
    if min_dist <= max_ext * 2.5 + 0.1:
        return punto_riel.copy()
    return centro


def riel_toca_perfiles(r_span, pa, pb):
    ca = sum(pa, Vector((0.0, 0.0, 0.0))) / len(pa)
    cb = sum(pb, Vector((0.0, 0.0, 0.0))) / len(pb)
    size_a = max((p - ca).length for p in pa)
    size_b = max((p - cb).length for p in pb)
    d_a = min((p - r_span[0]).length for p in pa)
    d_b = min((p - r_span[-1]).length for p in pb)
    return (d_a <= max(0.05, size_a * 0.25)) and (d_b <= max(0.05, size_b * 0.25))


def transportar_perfil(perfil, riel_pts, desde_fin=False):
    frames = parallel_transport_frames(riel_pts)
    M = len(riel_pts)
    anchor_idx = M - 1 if desde_fin else 0
    pivot = calcular_pivote_perfil(perfil, riel_pts[anchor_idx])
    t0, n0, b0 = frames[anchor_idx]

    coords_locales = []
    for p in perfil:
        d = p - pivot
        coords_locales.append((d.dot(t0), d.dot(n0), d.dot(b0)))

    anillos = []
    for j in range(M):
        tj, nj, bj = frames[j]
        orig = riel_pts[j]
        anillo = [orig + u * tj + v * nj + w * bj for (u, v, w) in coords_locales]
        anillos.append(anillo)
    return anillos


def sweep_guia_relativa_1riel(pa, pb, r_span):
    nv = len(r_span)
    nu = len(pa)
    frames = parallel_transport_frames(r_span)
    t_ini = frames[0][0]
    t_fin = frames[-1][0]

    ca = sum(pa, Vector((0.0, 0.0, 0.0))) / nu
    cb = sum(pb, Vector((0.0, 0.0, 0.0))) / nu

    anillos = []
    for j in range(nv):
        v = j / (nv - 1)
        t_curr = frames[j][0]
        q_fwd = t_ini.rotation_difference(t_curr)
        q_bwd = t_fin.rotation_difference(t_curr)

        l_rail = r_span[0].lerp(r_span[-1], v)
        delta_j = r_span[j] - l_rail

        ring = []
        for i in range(nu):
            p_a_rot = ca + (q_fwd @ (pa[i] - ca))
            p_b_rot = cb + (q_bwd @ (pb[i] - cb))
            ring.append(p_a_rot.lerp(p_b_rot, v) + delta_j)
        anillos.append(ring)
    return anillos


def dividir_riel_por_tramos(riel_raw, perfiles_slice, nv, modo_borde, max_pts, grado):
    num_tramos = len(perfiles_slice) - 1
    if num_tramos <= 1:
        return [evaluar_borde(riel_raw, nv, modo_borde, max_pts, grado)]

    dens = max(120, num_tramos * nv * 4)
    riel_denso = evaluar_borde(riel_raw, dens, modo_borde, max_pts, grado)

    cortes = [0]
    for k in range(1, num_tramos):
        pk = perfiles_slice[k]
        prev = cortes[-1] + 1
        max_idx = dens - (num_tramos - k)
        mejor_idx = prev
        mejor_d = None
        for idx in range(prev, max_idx + 1):
            d = min((riel_denso[idx] - p).length_squared for p in pk)
            if mejor_d is None or d < mejor_d:
                mejor_d = d
                mejor_idx = idx
        cortes.append(mejor_idx)
    cortes.append(dens - 1)

    tramos = []
    for k in range(num_tramos):
        sub_pts = riel_denso[cortes[k]:cortes[k + 1] + 1]
        tramos.append(evaluar_borde(sub_pts, nv, modo_borde, max_pts, grado))
    return tramos


def pesos_rieles_rbf(u, u_rails, cerrada):
    M = len(u_rails)
    if M == 1:
        return [1.0]

    g = []
    for r in range(M):
        prod = 1.0
        for s in range(M):
            if r == s:
                continue
            if cerrada:
                d = abs(math.sin(math.pi * (u - u_rails[s])))
            else:
                d = abs(u - u_rails[s])
            prod *= d * d
        g.append(prod)

    total = sum(g)
    if total < 1e-12:
        best = min(range(M), key=lambda r: abs(u - u_rails[r]))
        return [1.0 if r == best else 0.0 for r in range(M)]
    return [val / total for val in g]


def construir_malla_loft(anillos, cerrado_u):
    nu = len(anillos[0])
    nv_total = len(anillos)
    verts = []
    for j in range(nv_total):
        verts.extend(anillos[j])

    faces = []
    max_i = nu if cerrado_u else nu - 1
    for j in range(nv_total - 1):
        row0 = j * nu
        row1 = (j + 1) * nu
        for i in range(max_i):
            i_next = (i + 1) % nu
            faces.append([row0 + i, row0 + i_next, row1 + i_next, row1 + i])
    return verts, faces


def generar_loft_avanzado(context):
    scene = context.scene
    nu = scene.coons_auto_res_u
    nv = scene.coons_auto_res_v
    modo_borde = scene.coons_auto_ecuacion_borde
    modo_riel = scene.coons_auto_modo_riel
    max_pts = scene.coons_auto_max_pts
    grado = scene.coons_auto_grado

    perfiles_items = [item for item in scene.coons_auto_perfiles if item.obj is not None]
    rieles_items = [item for item in scene.coons_auto_rieles if item.obj is not None]

    if not perfiles_items:
        raise ValueError("Add at least 1 profile to the Profiles list.")

    if len(perfiles_items) == 1 and not rieles_items:
        raise ValueError("With only 1 profile, you need to add at least 1 rail.")

    perfiles_raw = []
    cerradas_p = []
    for item in perfiles_items:
        pts, cerr = obtener_puntos_reales(item.obj)
        perfiles_raw.append(pts)
        cerradas_p.append(cerr)

    cerrado_u = all(cerradas_p)

    perfiles = []
    for idx, (pts, cerr) in enumerate(zip(perfiles_raw, cerradas_p)):
        if cerr:
            p_res = resamplear_lazo_cerrado(pts, nu)
            if idx > 0:
                p_res = alinear_lazos_cerrados(perfiles[-1], p_res)
        else:
            p_res = evaluar_borde(pts, nu, modo_borde, max_pts, grado)
            if idx > 0:
                p_res = alinear_curva_abierta(perfiles[-1], p_res)
        perfiles.append(p_res)

    K = len(perfiles)

    if K == 1:
        r_pts_raw, r_cerr = obtener_puntos_reales(rieles_items[0].obj)
        if r_cerr:
            riel = resamplear_lazo_cerrado(r_pts_raw, nv)
            riel.append(riel[0].copy())
        else:
            riel = evaluar_borde(r_pts_raw, nv, modo_borde, max_pts, grado)
            if (riel[-1] - perfiles[0][0]).length < (riel[0] - perfiles[0][0]).length:
                riel = list(reversed(riel))

        anillos = transportar_perfil(perfiles[0], riel, desde_fin=False)
        verts, faces = construir_malla_loft(anillos, cerrado_u)
        return finalizar_superficie(context, verts, faces, soldar=r_cerr, base_nombre="Coons_Loft")

    tramos_por_span = defaultdict(list)

    for item in rieles_items:
        a = max(0, min(K - 1, item.perfil_inicio - 1))
        b = max(0, min(K - 1, item.perfil_fin - 1))
        if a == b:
            continue
        if a > b:
            a, b = b, a

        r_raw, _ = obtener_puntos_reales(item.obj)
        d_ini_a = min((r_raw[0] - p).length_squared for p in perfiles[a])
        d_fin_a = min((r_raw[-1] - p).length_squared for p in perfiles[a])
        if d_fin_a < d_ini_a:
            r_raw = list(reversed(r_raw))

        tramos_riel = dividir_riel_por_tramos(r_raw, perfiles[a:b + 1], nv, modo_borde, max_pts, grado)
        for offset_s, r_span in enumerate(tramos_riel):
            s_idx = a + offset_s
            pa = perfiles[s_idx]
            i_attach = min(range(nu), key=lambda i: (pa[i] - r_span[0]).length_squared)
            u_attach = (i_attach / nu) if cerrado_u else (i_attach / (nu - 1))
            tramos_por_span[s_idx].append((u_attach, r_span))

    if not any(tramos_por_span.values()):
        anillos = []
        if K == 2:
            for j in range(nv):
                v = j / (nv - 1)
                anillos.append([perfiles[0][i].lerp(perfiles[1][i], v) for i in range(nu)])
        else:
            total_v = (K - 1) * (nv - 1) + 1
            columnas = [
                evaluar_borde([perfiles[k][i] for k in range(K)], total_v, modo_borde, max(K, max_pts), grado)
                for i in range(nu)
            ]
            for j in range(total_v):
                anillos.append([columnas[i][j] for i in range(nu)])

        verts, faces = construir_malla_loft(anillos, cerrado_u)
        return finalizar_superficie(context, verts, faces, soldar=False, base_nombre="Coons_Loft")

    anillos_totales = []
    for s in range(K - 1):
        pa = perfiles[s]
        pb = perfiles[s + 1]
        rieles_span = tramos_por_span.get(s, [])

        if not rieles_span:
            anillos_span = [
                [pa[i].lerp(pb[i], j / (nv - 1)) for i in range(nu)]
                for j in range(nv)
            ]
        elif len(rieles_span) == 1:
            _, r_span = rieles_span[0]
            if modo_riel == 'EXACTO':
                usar_exacto = True
            elif modo_riel == 'GUIA':
                usar_exacto = False
            else:
                usar_exacto = riel_toca_perfiles(r_span, pa, pb)

            if usar_exacto:
                fwd = transportar_perfil(pa, r_span, desde_fin=False)
                bwd = transportar_perfil(pb, r_span, desde_fin=True)
                anillos_span = [
                    [fwd[j][i].lerp(bwd[j][i], j / (nv - 1)) for i in range(nu)]
                    for j in range(nv)
                ]
            else:
                anillos_span = sweep_guia_relativa_1riel(pa, pb, r_span)
        else:
            rieles_unicos = []
            for u_r, r_span in rieles_span:
                if not any(abs(u_r - u_ex) < 1e-4 for u_ex, _, _ in rieles_unicos):
                    if modo_riel == 'EXACTO':
                        exacto_r = True
                    elif modo_riel == 'GUIA':
                        exacto_r = False
                    else:
                        exacto_r = riel_toca_perfiles(r_span, pa, pb)
                    rieles_unicos.append((u_r, r_span, exacto_r))

            u_vals = [u_r for u_r, _, _ in rieles_unicos]
            anillos_span = []
            for j in range(nv):
                v = j / (nv - 1)
                q_base = [pa[i].lerp(pb[i], v) for i in range(nu)]
                deltas = []
                for u_r, r_span, exacto_r in rieles_unicos:
                    if exacto_r:
                        idx_r = round(u_r * (nu if cerrado_u else (nu - 1))) % nu
                        deltas.append(r_span[j] - q_base[idx_r])
                    else:
                        l_rail = r_span[0].lerp(r_span[-1], v)
                        deltas.append(r_span[j] - l_rail)

                ring = []
                for i in range(nu):
                    u = (i / nu) if cerrado_u else (i / (nu - 1))
                    ws = pesos_rieles_rbf(u, u_vals, cerrado_u)
                    despl = Vector((0.0, 0.0, 0.0))
                    for w, d in zip(ws, deltas):
                        despl += w * d
                    ring.append(q_base[i] + despl)
                anillos_span.append(ring)

        if s > 0:
            anillos_span = anillos_span[1:]
        anillos_totales.extend(anillos_span)

    verts, faces = construir_malla_loft(anillos_totales, cerrado_u)
    return finalizar_superficie(context, verts, faces, soldar=False, base_nombre="Coons_Loft")


# ==============================================================================
# ADDON COLLECTION, UNIQUE NAMING AND FINALIZATION
# ==============================================================================
def esta_en_escena(col, root):
    if col.name in root.children:
        return True
    return any(esta_en_escena(col, child) for child in root.children)


def obtener_coleccion_addon(context, nombre="Coons Auto"):
    col = bpy.data.collections.get(nombre)
    if col is None:
        col = bpy.data.collections.new(nombre)
    if not esta_en_escena(col, context.scene.collection):
        context.scene.collection.children.link(col)
    return col


def obtener_nombre_unico(base="Coons_AutoSurf"):
    if base not in bpy.data.objects and base not in bpy.data.meshes and base not in bpy.data.curves:
        return base
    i = 1
    while True:
        candidato = f"{base}_{i:03d}"
        if (
            candidato not in bpy.data.objects
            and candidato not in bpy.data.meshes
            and candidato not in bpy.data.curves
        ):
            return candidato
        i += 1


def finalizar_superficie(context, verts, faces, soldar, base_nombre="Coons_AutoSurf"):
    col = obtener_coleccion_addon(context, "Coons Auto")
    nombre = obtener_nombre_unico(base_nombre)

    mesh = bpy.data.meshes.new(nombre)
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    if soldar:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(nombre, mesh)
    col.objects.link(obj)

    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return nombre


def generar_desde_datos(context, datos_curvas):
    scene = context.scene
    nu = scene.coons_auto_res_u
    nv = scene.coons_auto_res_v
    max_pts = scene.coons_auto_max_pts
    grado = scene.coons_auto_grado
    modo_sup = scene.coons_auto_ecuacion_sup
    modo_borde = scene.coons_auto_ecuacion_borde
    iteraciones = scene.coons_auto_iteraciones

    N = len(datos_curvas)
    curvas_raw = [p for p, _ in datos_curvas]
    cerradas = [c for _, c in datos_curvas]

    if N == 2 and cerradas[0] and cerradas[1]:
        loop1 = resamplear_lazo_cerrado(curvas_raw[0], nu)
        loop2 = resamplear_lazo_cerrado(curvas_raw[1], nu)
        loop2 = alinear_lazos_cerrados(loop1, loop2)
        verts, faces = construir_puente_cerrado(loop1, loop2, nv)
        verts = aplicar_solver_superficie(verts, faces, modo_sup, iteraciones)
        return finalizar_superficie(context, verts, faces, soldar=False)

    curvas_para_orden = [limitar_puntos(pts, max_pts) for pts in curvas_raw] if modo_borde == 'POLINOMICO' else curvas_raw
    orden, direcciones = ordenar_lazo(curvas_para_orden)

    curvas_ordenadas = []
    for pos, idx in enumerate(orden):
        pts = curvas_raw[idx]
        if direcciones[idx] == 'backward':
            pts = list(reversed(pts))

        if N == 2 or N > 4:
            target_len = nu
        else:
            target_len = nu if pos in (0, 2) else nv

        pts = evaluar_borde(pts, target_len, modo_borde, max_pts, grado)
        curvas_ordenadas.append(pts)

    if N <= 4:
        verts, faces = construir_quad(curvas_ordenadas, nu, nv)
        verts = aplicar_solver_superficie(verts, faces, modo_sup, iteraciones)
        return finalizar_superficie(context, verts, faces, soldar=False)
    else:
        if modo_sup == 'COONS_BILINEAL':
            verts, faces = construir_abanico(curvas_ordenadas, nu, nv)
            return finalizar_superficie(context, verts, faces, soldar=True)
        else:
            verts, faces = construir_malla_nlados(curvas_ordenadas, nu, nv)
            verts = aplicar_solver_superficie(verts, faces, modo_sup, iteraciones)
            return finalizar_superficie(context, verts, faces, soldar=False)


# ==============================================================================
# PROPERTY GROUPS & UI LISTS FOR PROFILES AND RAILS (ADVANCED LOFT)
# ==============================================================================
class CoonsPerfilItem(bpy.types.PropertyGroup):
    obj: bpy.props.PointerProperty(name="Profile", type=bpy.types.Object)


class CoonsRielItem(bpy.types.PropertyGroup):
    obj: bpy.props.PointerProperty(name="Rail", type=bpy.types.Object)
    perfil_inicio: bpy.props.IntProperty(
        name="From P",
        description="Start profile index (P1, P2, ...)",
        default=1, min=1, max=999,
    )
    perfil_fin: bpy.props.IntProperty(
        name="To P",
        description="End profile index (P1, P2, ...)",
        default=2, min=1, max=999,
    )


class COONS_UL_perfiles(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if item.obj is not None:
            ic = 'CURVE_DATA' if item.obj.type == 'CURVE' else 'MESH_DATA'
            layout.label(text=f"P{index + 1}: {item.obj.name}", icon=ic)
        else:
            layout.label(text=f"P{index + 1}: (Deleted object)", icon='ERROR')


class COONS_UL_rieles(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        if item.obj is not None:
            ic = 'CURVE_DATA' if item.obj.type == 'CURVE' else 'MESH_DATA'
            row.label(text=f"R{index + 1}: {item.obj.name}", icon=ic)
        else:
            row.label(text=f"R{index + 1}: (Deleted)", icon='ERROR')
        row.label(text=f"[P{item.perfil_inicio} → P{item.perfil_fin}]")


# ==============================================================================
# MAIN OPERATORS & UTILITIES
# ==============================================================================
class COONS_OT_preset_todoterreno(bpy.types.Operator):
    bl_idname = "coons.preset_todoterreno"
    bl_label = "Best All-Around"
    bl_description = "Applies the best all-around settings: Biharmonic + Catmull-Rom + 16x16 + 120 iterations"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        scene.coons_auto_ecuacion_sup = 'BIARMONICO'
        scene.coons_auto_ecuacion_borde = 'CATMULL_ROM'
        scene.coons_auto_res_u = 16
        scene.coons_auto_res_v = 16
        scene.coons_auto_max_lados = 8
        scene.coons_auto_iteraciones = 120
        self.report({'INFO'}, "Preset 'Best All-Around' applied.")
        return {'FINISHED'}


class COONS_OT_preset_defecto(bpy.types.Operator):
    bl_idname = "coons.preset_defecto"
    bl_label = "★ Default"
    bl_description = "Restores original default settings (Coons Bilinear + Pure Polynomial)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        scene.coons_auto_ecuacion_sup = 'COONS_BILINEAL'
        scene.coons_auto_ecuacion_borde = 'POLINOMICO'
        scene.coons_auto_res_u = 14
        scene.coons_auto_res_v = 14
        scene.coons_auto_max_lados = 8
        scene.coons_auto_iteraciones = 80
        scene.coons_auto_max_pts = 5
        scene.coons_auto_grado = 4
        self.report({'INFO'}, "Original '★ Default' settings restored.")
        return {'FINISHED'}


class COONS_OT_desde_seleccion(bpy.types.Operator):
    bl_idname = "coons.desde_seleccion"
    bl_label = "Generate Surface (Selection)"
    bl_description = "Generates a surface from 2 to N selected curves/meshes"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        max_lados = scene.coons_auto_max_lados
        objs = [o for o in context.selected_objects if o.type in ('CURVE', 'MESH')]

        if len(objs) < 2 or len(objs) > max_lados:
            self.report({'ERROR'}, f"Select between 2 and {max_lados} curves/meshes.")
            return {'CANCELLED'}

        try:
            datos_curvas = [obtener_puntos_reales(o) for o in objs]
            nombre = generar_desde_datos(context, datos_curvas)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        self.report({'INFO'}, f"Surface '{nombre}' created in collection 'Coons Auto'.")
        return {'FINISHED'}


class COONS_OT_reparar_malla(bpy.types.Operator):
    """Repairs corrupted normals, duplicate vertices, and shading on the active mesh"""
    bl_idname = "coons.reparar_malla"
    bl_label = "Repair Mesh & Normals"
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


class COONS_OT_subdivide_simplify(bpy.types.Operator):
    """Subdivides the longest edge or simplifies lines to match an exact vertex count"""
    bl_idname = "coons.subdivide_simplify"
    bl_label = "Subdivide & Simplify Lines"
    bl_description = "Adjusts selected mesh lines to an exact vertex count"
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
        """Return the ordered points of the line in LOCAL coordinates."""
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
        """Insert midpoints on the LONGEST edge (measured in world space)."""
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
        nombre = obtener_nombre_unico(f"{base_name}_simplified")
        me = bpy.data.meshes.new(nombre)
        ob = bpy.data.objects.new(nombre, me)
        col = obtener_coleccion_addon(context, "Coons Auto")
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
        if not any(o.type == 'MESH' for o in context.selected_objects):
            self.report({'WARNING'}, "Select at least one mesh.")
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "target_verts")
        layout.label(text=f"Target: {self.target_verts} verts", icon='CHECKMARK')

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        selected = [o for o in context.selected_objects if o.type == 'MESH']
        if not selected:
            self.report({'WARNING'}, "Select at least one mesh.")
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


# ==============================================================================
# OPERATORS: NURBS PATH FROM SELECTION
# ==============================================================================
class COONS_OT_path_store_selection(bpy.types.Operator):
    """Stores selected elements in the order they were selected"""
    bl_idname = "coons.path_store_selection"
    bl_label = "Store Selection"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global COONS_STORED_PATH_POINTS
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

        COONS_STORED_PATH_POINTS.extend(new_coords)
        self.report({'INFO'}, f"Stored {len(new_coords)} point(s). Total: {len(COONS_STORED_PATH_POINTS)}")
        return {'FINISHED'}


class COONS_OT_path_clear_selection(bpy.types.Operator):
    """Clears the stored points array for NURBS Path"""
    bl_idname = "coons.path_clear_selection"
    bl_label = "Clear List"

    def execute(self, context):
        global COONS_STORED_PATH_POINTS
        COONS_STORED_PATH_POINTS.clear()
        self.report({'INFO'}, "Point list cleared.")
        return {'FINISHED'}


class COONS_OT_path_create_nurbs(bpy.types.Operator):
    """Creates a NURBS Path passing through the stored points"""
    bl_idname = "coons.path_create_nurbs"
    bl_label = "Create NURBS Path"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global COONS_STORED_PATH_POINTS

        if len(COONS_STORED_PATH_POINTS) < 2:
            self.report({'ERROR'}, "You need at least 2 stored points.")
            return {'CANCELLED'}

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bpy.ops.curve.primitive_nurbs_path_add(
            enter_editmode=False,
            align='WORLD',
            location=(0, 0, 0),
            scale=(1, 1, 1)
        )

        curve_obj = context.active_object
        curve_data = curve_obj.data

        nombre = obtener_nombre_unico("Coons_Path")
        curve_obj.name = nombre
        curve_data.name = nombre

        col = obtener_coleccion_addon(context, "Coons Auto")
        for c in list(curve_obj.users_collection):
            c.objects.unlink(curve_obj)
        col.objects.link(curve_obj)

        curve_data.splines.clear()
        spline = curve_data.splines.new('NURBS')
        spline.points.add(len(COONS_STORED_PATH_POINTS) - 1)

        inv_matrix = curve_obj.matrix_world.inverted()
        for i, coord in enumerate(COONS_STORED_PATH_POINTS):
            local_coord = inv_matrix @ coord
            spline.points[i].co = (local_coord.x, local_coord.y, local_coord.z, 1.0)

        spline.order_u = min(4, len(COONS_STORED_PATH_POINTS))
        spline.use_endpoint_u = True

        self.report({'INFO'}, f"NURBS curve '{nombre}' created with {len(COONS_STORED_PATH_POINTS)} points.")
        return {'FINISHED'}


# ==============================================================================
# OPERATORS: PROFILES AND RAILS (ADVANCED LOFT)
# ==============================================================================
class COONS_OT_add_perfil(bpy.types.Operator):
    bl_idname = "coons.add_perfil"
    bl_label = "Add Profile"
    bl_description = "Stores selected curves/meshes as Profiles (P1, P2, ...)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        objs = [o for o in context.selected_objects if o.type in ('CURVE', 'MESH')]
        if not objs:
            self.report({'WARNING'}, "Select at least one curve or mesh.")
            return {'CANCELLED'}

        existentes = {item.obj for item in scene.coons_auto_perfiles if item.obj is not None}
        agregados = 0
        for o in objs:
            if o not in existentes:
                item = scene.coons_auto_perfiles.add()
                item.obj = o
                agregados += 1
        scene.coons_auto_perfil_idx = max(0, len(scene.coons_auto_perfiles) - 1)
        self.report({'INFO'}, f"Added {agregados} profile(s).")
        return {'FINISHED'}


class COONS_OT_del_perfil(bpy.types.Operator):
    bl_idname = "coons.del_perfil"
    bl_label = "Remove Profile"
    bl_description = "Removes the selected profile from the list"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        idx = scene.coons_auto_perfil_idx
        if 0 <= idx < len(scene.coons_auto_perfiles):
            scene.coons_auto_perfiles.remove(idx)
            scene.coons_auto_perfil_idx = max(0, min(idx, len(scene.coons_auto_perfiles) - 1))
        return {'FINISHED'}


class COONS_OT_clear_perfiles(bpy.types.Operator):
    bl_idname = "coons.clear_perfiles"
    bl_label = "Clear Profiles"
    bl_description = "Removes all stored profiles"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        context.scene.coons_auto_perfiles.clear()
        context.scene.coons_auto_perfil_idx = 0
        return {'FINISHED'}


class COONS_OT_move_perfil(bpy.types.Operator):
    bl_idname = "coons.move_perfil"
    bl_label = "Move Profile"
    bl_description = "Changes profile order in the array (P1, P2, ...)"
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.EnumProperty(items=[('UP', "Up", ""), ('DOWN', "Down", "")])

    def execute(self, context):
        scene = context.scene
        idx = scene.coons_auto_perfil_idx
        n = len(scene.coons_auto_perfiles)
        if n < 2:
            return {'CANCELLED'}
        new_idx = idx - 1 if self.direction == 'UP' else idx + 1
        if 0 <= new_idx < n:
            scene.coons_auto_perfiles.move(idx, new_idx)
            scene.coons_auto_perfil_idx = new_idx
        return {'FINISHED'}


class COONS_OT_add_riel(bpy.types.Operator):
    bl_idname = "coons.add_riel"
    bl_label = "Add Rail"
    bl_description = "Stores selected curves/meshes as Rails (R1, R2, ...)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        objs = [o for o in context.selected_objects if o.type in ('CURVE', 'MESH')]
        if not objs:
            self.report({'WARNING'}, "Select at least one curve or mesh for the rail.")
            return {'CANCELLED'}

        existentes = {item.obj for item in scene.coons_auto_rieles if item.obj is not None}
        fin_def = max(2, len(scene.coons_auto_perfiles))
        agregados = 0
        for o in objs:
            if o not in existentes:
                item = scene.coons_auto_rieles.add()
                item.obj = o
                item.perfil_inicio = 1
                item.perfil_fin = fin_def
                agregados += 1
        scene.coons_auto_riel_idx = max(0, len(scene.coons_auto_rieles) - 1)
        self.report({'INFO'}, f"Added {agregados} rail(s).")
        return {'FINISHED'}


class COONS_OT_del_riel(bpy.types.Operator):
    bl_idname = "coons.del_riel"
    bl_label = "Remove Rail"
    bl_description = "Removes the selected rail from the list"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        idx = scene.coons_auto_riel_idx
        if 0 <= idx < len(scene.coons_auto_rieles):
            scene.coons_auto_rieles.remove(idx)
            scene.coons_auto_riel_idx = max(0, min(idx, len(scene.coons_auto_rieles) - 1))
        return {'FINISHED'}


class COONS_OT_clear_rieles(bpy.types.Operator):
    bl_idname = "coons.clear_rieles"
    bl_label = "Clear Rails"
    bl_description = "Removes all stored rails"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        context.scene.coons_auto_rieles.clear()
        context.scene.coons_auto_riel_idx = 0
        return {'FINISHED'}


class COONS_OT_generar_avanzado(bpy.types.Operator):
    bl_idname = "coons.generar_avanzado"
    bl_label = "Generate Loft / Rails"
    bl_description = "Generates a Loft / Sweep surface using the stored Profiles and Rails"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            nombre = generar_loft_avanzado(context)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        self.report({'INFO'}, f"Surface '{nombre}' created in collection 'Coons Auto'.")
        return {'FINISHED'}


# ==============================================================================
# UI PANELS
# ==============================================================================
class VIEW3D_PT_coons_auto(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Coons Auto'
    bl_label = "Coons / N-Sided Multi-Equation"

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        box_preset = layout.box()
        box_preset.label(text="Quick Presets:", icon='PRESET')
        row_p = box_preset.row(align=True)
        row_p.operator("coons.preset_todoterreno", icon='SHADERFX', text="Best All-Around")
        row_p.operator("coons.preset_defecto", icon='LOOP_BACK', text="★ Default")

        box_eq = layout.box()
        box_eq.label(text="Equation Selector:", icon='RNA')
        box_eq.prop(scene, "coons_auto_ecuacion_sup", text="Patch")
        box_eq.prop(scene, "coons_auto_ecuacion_borde", text="Edges")

        box_uv = layout.box()
        box_uv.label(text="U / V Resolution:", icon='GRID')
        row = box_uv.row(align=True)
        row.prop(scene, "coons_auto_res_u", text="U")
        row.prop(scene, "coons_auto_res_v", text="V")

        box_n = layout.box()
        box_n.label(text="N-Sided Patch & Solver:", icon='MESH_GRID')
        box_n.prop(scene, "coons_auto_max_lados", text="Max Sides (N)")
        if scene.coons_auto_ecuacion_sup != 'COONS_BILINEAL':
            box_n.prop(scene, "coons_auto_iteraciones", text="Solver Iterations")

        if scene.coons_auto_ecuacion_borde == 'POLINOMICO':
            box_p = layout.box()
            box_p.label(text="Pure Polynomial (Default):", icon='IPO_BEZIER')
            box_p.prop(scene, "coons_auto_max_pts", text="Max Points")
            box_p.prop(scene, "coons_auto_grado", text="Poly Degree")

        layout.separator()
        col_act = layout.column(align=True)
        col_act.scale_y = 1.25
        col_act.operator("coons.desde_seleccion", icon='SURFACE_NCURVE', text="Generate Surface")
        col_act.operator("coons.subdivide_simplify", icon='LINENUMBERS_ON', text="Subdivide & Simplify Lines")
        col_act.operator("coons.reparar_malla", icon='AUTO', text="Repair Mesh & Normals!")


class VIEW3D_PT_coons_avanzado(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Coons Auto'
    bl_parent_id = "VIEW3D_PT_coons_auto"
    bl_label = "Advanced: Loft & Rails"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        box_p = layout.box()
        box_p.label(text=f"Profiles ({len(scene.coons_auto_perfiles)}):", icon='OUTLINER_DATA_CURVE')
        row = box_p.row()
        row.template_list(
            "COONS_UL_perfiles", "",
            scene, "coons_auto_perfiles",
            scene, "coons_auto_perfil_idx",
            rows=3,
        )
        col_btn = row.column(align=True)
        col_btn.operator("coons.add_perfil", icon='ADD', text="")
        col_btn.operator("coons.del_perfil", icon='REMOVE', text="")
        col_btn.separator()
        col_btn.operator("coons.move_perfil", icon='TRIA_UP', text="").direction = 'UP'
        col_btn.operator("coons.move_perfil", icon='TRIA_DOWN', text="").direction = 'DOWN'
        col_btn.separator()
        col_btn.operator("coons.clear_perfiles", icon='TRASH', text="")

        box_r = layout.box()
        box_r.label(text=f"Rails ({len(scene.coons_auto_rieles)}):", icon='MOD_CURVE')
        row_r = box_r.row()
        row_r.template_list(
            "COONS_UL_rieles", "",
            scene, "coons_auto_rieles",
            scene, "coons_auto_riel_idx",
            rows=3,
        )
        col_rbtn = row_r.column(align=True)
        col_rbtn.operator("coons.add_riel", icon='ADD', text="")
        col_rbtn.operator("coons.del_riel", icon='REMOVE', text="")
        col_rbtn.separator()
        col_rbtn.operator("coons.clear_rieles", icon='TRASH', text="")

        idx_r = scene.coons_auto_riel_idx
        if 0 <= idx_r < len(scene.coons_auto_rieles):
            riel = scene.coons_auto_rieles[idx_r]
            sub = box_r.box()
            sub.label(text=f"Active Range for R{idx_r + 1}:", icon='ARROW_LEFTRIGHT')
            row_rng = sub.row(align=True)
            row_rng.prop(riel, "perfil_inicio", text="From P")
            row_rng.prop(riel, "perfil_fin", text="To P")

        box_r.prop(scene, "coons_auto_modo_riel", text="Mode")

        layout.separator()
        layout.operator("coons.generar_avanzado", icon='SURFACE_NSURFACE', text="Generate Loft / Rails")


class VIEW3D_PT_coons_nurbs_path(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Coons Auto'
    bl_parent_id = "VIEW3D_PT_coons_auto"
    bl_label = "Utilities: NURBS Path"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        global COONS_STORED_PATH_POINTS

        box = layout.box()
        col = box.column(align=True)
        col.operator("coons.path_store_selection", icon='ADD', text="Store Selection (Edit)")
        col.operator("coons.path_clear_selection", icon='TRASH', text="Clear List")

        box.label(text=f"Stored Points: {len(COONS_STORED_PATH_POINTS)}")

        col2 = layout.column()
        col2.enabled = len(COONS_STORED_PATH_POINTS) >= 2
        col2.operator("coons.path_create_nurbs", icon='CURVE_PATH', text="Create NURBS Path")


# ==============================================================================
# REGISTRATION
# ==============================================================================
CLASSES = (
    CoonsPerfilItem,
    CoonsRielItem,
    COONS_UL_perfiles,
    COONS_UL_rieles,
    COONS_OT_preset_todoterreno,
    COONS_OT_preset_defecto,
    COONS_OT_desde_seleccion,
    COONS_OT_reparar_malla,
    COONS_OT_subdivide_simplify,
    COONS_OT_path_store_selection,
    COONS_OT_path_clear_selection,
    COONS_OT_path_create_nurbs,
    COONS_OT_add_perfil,
    COONS_OT_del_perfil,
    COONS_OT_clear_perfiles,
    COONS_OT_move_perfil,
    COONS_OT_add_riel,
    COONS_OT_del_riel,
    COONS_OT_clear_rieles,
    COONS_OT_generar_avanzado,
    VIEW3D_PT_coons_auto,
    VIEW3D_PT_coons_avanzado,
    VIEW3D_PT_coons_nurbs_path,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.coons_auto_ecuacion_sup = bpy.props.EnumProperty(
        name="Surface Equation",
        description="Equation used to fill the interior of the patch",
        items=[
            ('COONS_BILINEAL', "Coons Bilinear ★ (Default)", "Classic bilinear Coons patch (default method)"),
            ('LAPLACIANO', "Laplacian (∇² = 0)", "Minimal-tension harmonic surface for 2..N sides"),
            ('BIARMONICO', "Biharmonic (∇⁴ = 0)", "Minimum-curvature elastic surface for 2..N sides (no center spike)"),
        ],
        default='COONS_BILINEAL',
    )
    bpy.types.Scene.coons_auto_ecuacion_borde = bpy.props.EnumProperty(
        name="Boundary Equation",
        description="Equation used to interpolate the boundary curves",
        items=[
            ('POLINOMICO', "Pure Polynomial ★ (Default)", "Vandermonde / least-squares polynomial (default method)"),
            ('CATMULL_ROM', "Centripetal Catmull-Rom", "Passes through all real points without oscillating"),
            ('SPLINE_CUBICA', "Natural Cubic Spline (C²)", "Smooth C² cubic interpolation through all points"),
        ],
        default='POLINOMICO',
    )
    bpy.types.Scene.coons_auto_modo_riel = bpy.props.EnumProperty(
        name="Rail Mode",
        description="How rails behave relative to the profiles",
        items=[
            ('AUTO', "Auto ★ (Touch or Guide)", "Snaps to rail if touching profile; acts as a relative guide if detached"),
            ('GUIA', "Relative Guide (No Intersect)", "Keeps profiles fixed and copies rail curvature even when offset"),
            ('EXACTO', "Exact Contact", "Forces the surface to pass through exact rail coordinates"),
        ],
        default='AUTO',
    )
    bpy.types.Scene.coons_auto_res_u = bpy.props.IntProperty(
        name="U Resolution",
        description="Vertices along U",
        default=14, min=3, max=200,
    )
    bpy.types.Scene.coons_auto_res_v = bpy.props.IntProperty(
        name="V Resolution",
        description="Vertices along V",
        default=14, min=2, max=200,
    )
    bpy.types.Scene.coons_auto_max_lados = bpy.props.IntProperty(
        name="Max Sides (N)",
        description="Maximum number of curves/sides allowed for the patch",
        default=8, min=2, max=32,
    )
    bpy.types.Scene.coons_auto_iteraciones = bpy.props.IntProperty(
        name="Solver Iterations",
        description="Solver iterations used for large meshes",
        default=80, min=5, max=1000,
    )
    bpy.types.Scene.coons_auto_max_pts = bpy.props.IntProperty(
        name="Max Points",
        description="Maximum sampled control points per open curve",
        default=5, min=2, max=50,
    )
    bpy.types.Scene.coons_auto_grado = bpy.props.IntProperty(
        name="Poly Degree",
        description="Polynomial degree (if lower than points-1, smooths via least squares)",
        default=4, min=1, max=20,
    )

    bpy.types.Scene.coons_auto_perfiles = bpy.props.CollectionProperty(type=CoonsPerfilItem)
    bpy.types.Scene.coons_auto_perfil_idx = bpy.props.IntProperty(default=0)
    bpy.types.Scene.coons_auto_rieles = bpy.props.CollectionProperty(type=CoonsRielItem)
    bpy.types.Scene.coons_auto_riel_idx = bpy.props.IntProperty(default=0)


def unregister():
    del bpy.types.Scene.coons_auto_riel_idx
    del bpy.types.Scene.coons_auto_rieles
    del bpy.types.Scene.coons_auto_perfil_idx
    del bpy.types.Scene.coons_auto_perfiles

    del bpy.types.Scene.coons_auto_grado
    del bpy.types.Scene.coons_auto_max_pts
    del bpy.types.Scene.coons_auto_iteraciones
    del bpy.types.Scene.coons_auto_max_lados
    del bpy.types.Scene.coons_auto_res_v
    del bpy.types.Scene.coons_auto_res_u
    del bpy.types.Scene.coons_auto_modo_riel
    del bpy.types.Scene.coons_auto_ecuacion_borde
    del bpy.types.Scene.coons_auto_ecuacion_sup

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
