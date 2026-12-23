import torch


@torch.no_grad()
def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
    """
    Pure-PyTorch drop-in replacement for custom_rasterizer_kernel.rasterize_image.
    - pos: [1, V, 4] or [V, 4] clip-space coordinates (x, y, z, w)
    - tri: [F, 3] triangle vertex indices
    - resolution: (H, W)
    Returns:
    - findices: [H, W] int32 (0 = background, 1..F = 1-based face index)
    - barycentric: [H, W, 3] float32
    """
    if pos.dim() == 3:
        pos = pos[0]

    H, W = int(resolution[0]), int(resolution[1])
    device = pos.device
    tri = tri.long()
    F_count = tri.shape[0]

    # Perspective divide to NDC [-1, 1]
    w = pos[:, 3:4].clamp(min=1e-6)
    ndc = pos[:, :3] / w  # [V, 3]

    # Convert NDC [-1, 1] to pixel coordinates [0, W-1] and [0, H-1]
    px = (ndc[:, 0] + 1.0) * 0.5 * W - 0.5
    py = (ndc[:, 1] + 1.0) * 0.5 * H - 0.5
    pz = ndc[:, 2]

    # Gather triangle vertices: [F, 3]
    x0, x1, x2 = px[tri[:, 0]], px[tri[:, 1]], px[tri[:, 2]]
    y0, y1, y2 = py[tri[:, 0]], py[tri[:, 1]], py[tri[:, 2]]
    z0, z1, z2 = pz[tri[:, 0]], pz[tri[:, 1]], pz[tri[:, 2]]

    # Signed double-area of each triangle
    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    valid_tri = area.abs() > 1e-8

    # Bounding boxes in pixel space
    min_x = torch.floor(torch.min(torch.min(x0, x1), x2)).clamp(0, W - 1).long()
    max_x = torch.ceil(torch.max(torch.max(x0, x1), x2)).clamp(0, W - 1).long()
    min_y = torch.floor(torch.min(torch.min(y0, y1), y2)).clamp(0, H - 1).long()
    max_y = torch.ceil(torch.max(torch.max(y0, y1), y2)).clamp(0, H - 1).long()

    valid_tri = valid_tri & (max_x >= min_x) & (max_y >= min_y)
    valid_indices = torch.nonzero(valid_tri, as_tuple=False).squeeze(-1)

    # Output buffers (flat H*W for fast scatter/z-buffering)
    depth_buf = torch.full((H * W,), float("inf"), dtype=torch.float32, device=device)
    findices_buf = torch.zeros((H * W,), dtype=torch.int32, device=device)
    bary_buf = torch.zeros((H * W, 3), dtype=torch.float32, device=device)

    if valid_indices.numel() == 0:
        return findices_buf.view(H, W), bary_buf.view(H, W, 3)

    # Process triangles in batches to keep peak VRAM tiny (<50MB even at 2048x2048)
    chunk_size = 2048
    eps = -1e-5

    for start in range(0, valid_indices.numel(), chunk_size):
        idx = valid_indices[start : start + chunk_size]

        tx0, tx1, tx2 = x0[idx], x1[idx], x2[idx]
        ty0, ty1, ty2 = y0[idx], y1[idx], y2[idx]
        tz0, tz1, tz2 = z0[idx], z1[idx], z2[idx]
        inv_area = 1.0 / area[idx]

        b_min_x, b_max_x = min_x[idx], max_x[idx]
        b_min_y, b_max_y = min_y[idx], max_y[idx]

        # Build local bounding-box grids per triangle in chunk
        widths = b_max_x - b_min_x + 1
        heights = b_max_y - b_min_y + 1
        counts = widths * heights

        # Repeat triangle index for every candidate pixel in its bounding box
        tri_repeat = torch.repeat_interleave(torch.arange(idx.shape[0], device=device), counts)
        if tri_repeat.numel() == 0:
            continue

        # Compute local (dx, dy) offsets inside each triangle's bounding box
        offsets = torch.arange(tri_repeat.numel(), device=device) - torch.repeat_interleave(
            torch.cumsum(counts, dim=0) - counts, counts
        )
        w_rep = widths[tri_repeat]
        gx = b_min_x[tri_repeat] + (offsets % w_rep)
        gy = b_min_y[tri_repeat] + (offsets // w_rep)

        px_f = gx.float()
        py_f = gy.float()

        # Barycentric weights
        w0 = ((tx1[tri_repeat] - px_f) * (ty2[tri_repeat] - py_f) - (ty1[tri_repeat] - py_f) * (tx2[tri_repeat] - px_f)) * inv_area[tri_repeat]
        w1 = ((tx2[tri_repeat] - px_f) * (ty0[tri_repeat] - py_f) - (ty2[tri_repeat] - py_f) * (tx0[tri_repeat] - px_f)) * inv_area[tri_repeat]
        w2 = 1.0 - w0 - w1

        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not inside.any():
            continue

        gx = gx[inside]
        gy = gy[inside]
        w0 = w0[inside].clamp(0.0, 1.0)
        w1 = w1[inside].clamp(0.0, 1.0)
        w2 = w2[inside].clamp(0.0, 1.0)
        t_local = tri_repeat[inside]

        # Interpolate depth
        z_val = w0 * tz0[t_local] + w1 * tz1[t_local] + w2 * tz2[t_local]
        flat_pix = gy * W + gx

        # Z-buffer resolve: sort furthest-to-nearest so nearest overwrites cleanly
        order = torch.argsort(z_val, descending=True)
        flat_pix = flat_pix[order]
        z_val = z_val[order]
        w0, w1, w2 = w0[order], w1[order], w2[order]
        global_tri_id = (idx[t_local[order]] + 1).to(torch.int32)

        closer = z_val < depth_buf[flat_pix]
        if closer.any():
            fp = flat_pix[closer]
            depth_buf[fp] = z_val[closer]
            findices_buf[fp] = global_tri_id[closer]
            bary_buf[fp, 0] = w0[closer]
            bary_buf[fp, 1] = w1[closer]
            bary_buf[fp, 2] = w2[closer]

    return findices_buf.view(H, W), bary_buf.view(H, W, 3)


def interpolate(col, findices, barycentric, tri):
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, axis=-2)
    return result.view(1, *result.shape)
