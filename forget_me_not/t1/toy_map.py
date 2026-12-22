"""Training-only obstacle labels. The deployed toy memory uses depth and odometry only."""

# 6 rows around the robot and 3 rows in front of the near blind zone.
# Cell edges stay contiguous. XY rotates with the current heading, including
# when reversing. The actor's 81-output auxiliary decoder stays unchanged.
X_EDGES = (-.56, -.40, -.24, -.08, .08, .24, .40, .70, 1.00, 1.30)
Y_EDGES = (-.54, -.42, -.30, -.18, -.06, .06, .18, .30, .42, .54)


def toy_heights(xp, xyz, yaw, boxes):
    """Rasterize the tallest intersecting toy per cell, in metres above ground.

    Use conservative projected box extents in the heading frame. Work on
    [batch,9,toys] for each axis before a single [batch,9,9,toys] reduction.
    Only training targets use this envelope, never physics or camera geometry.
    """
    c, s = xp.cos(yaw)[..., None], xp.sin(yaw)[..., None]
    dx = boxes[..., 0] - xyz[..., 0, None]
    dy = boxes[..., 1] - xyz[..., 1, None]
    hx, hy = boxes[..., 2], boxes[..., 3]

    def overlap(center, radius, edges):
        e = xp.asarray(list(edges), dtype=xp.float32)
        return (((center + radius)[..., None, :] > e[:-1, None]) &
                ((center - radius)[..., None, :] < e[1:, None]))

    along = overlap(dx*c + dy*s, xp.abs(c)*hx + xp.abs(s)*hy, X_EDGES)
    across = overlap(dy*c - dx*s, xp.abs(s)*hx + xp.abs(c)*hy, Y_EDGES)
    occupied = along[..., :, None, :] & across[..., None, :, :]
    top = xp.maximum(boxes[..., 4], 0.)
    height = xp.amax(xp.where(occupied, top[..., None, None, :], 0.), axis=-1)
    return height.reshape((*xyz.shape[:-1], 81))
