"""Instance-safe FBD primitives for the staged full-method reproduction.

No shared XML/PNG is edited. Geometry/UVs come from the compiled MuJoCo model,
so the compiler's centering, rotation and scaling are already accounted for.
Image arrays use LIBERO policy orientation (native readPixels rotated 180 deg).
Textures use MuJoCo/OpenGL buffer orientation; flip vertically for PNG export.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def visible_geom_mask(segmentation, geom_ids, geom_object_type):
    segmentation = np.asarray(segmentation)
    if segmentation.ndim != 3 or segmentation.shape[-1] != 2:
        raise ValueError("Expected native segmentation H x W x (object_type, object_id)")
    if not geom_ids:
        raise ValueError("No target geoms")
    return ((segmentation[..., 0] == geom_object_type)
            & np.isin(segmentation[..., 1], list(geom_ids)))


def perspective_matrix(fovy, width, height, near, far):
    if not 0 < near < far or width <= 0 or height <= 0 or not 0 < fovy < 180:
        raise ValueError("Invalid camera frustum")
    f = 1.0 / np.tan(np.deg2rad(fovy) / 2)
    p = np.zeros((4, 4), dtype=np.float32)
    # nvdiffrast and native readPixels both have bottom-up storage. Match the
    # policy's additional [::-1, ::-1] exactly; never flip UV to fix geometry.
    p[0, 0], p[1, 1] = -f / (width / height), -f
    p[2, 2], p[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    p[3, 2] = -1
    return p


def downsample_visibility(samples, scale):
    samples = np.asarray(samples, dtype=bool)
    if scale < 1 or samples.ndim != 2 or any(n % scale for n in samples.shape):
        raise ValueError("Invalid subpixel visibility dimensions")
    h, w = samples.shape
    return samples.reshape(h // scale, scale, w // scale, scale).any(axis=(1, 3))


def compose_visible(foreground, background, visible_mask, raster_mask):
    """Only replace pixels visible as this instance AND covered by its mesh.

    Missing coverage stays clean but is separately rejected by the coverage
    metric: preserving background is not allowed to hide geometric failures.
    All tensors are NHWC (mask NHW1). Texture gradients stay in foreground.
    """
    mask = visible_mask.bool() & raster_mask.bool()
    return torch.where(mask, foreground.clamp(0, 1), background)


@dataclass
class FrameContext:
    clean_rgb: np.ndarray
    visible_mask: np.ndarray
    segmentation: np.ndarray
    mvp: np.ndarray
    black_rgb: np.ndarray
    white_rgb: np.ndarray
    camera_name: str
    visibility_samples: np.ndarray


class NativeTarget:
    """Exact instance lookup and reversible updates of its private GPU texture.

    This stage supports a single textured visual mesh, as in Spatial's bowls.
    Shared texture slots or multi-mesh objects fail closed instead of silently
    modifying another instance. Later task suites must extend this explicitly.
    """
    def __init__(self, env, instance, camera_name="agentview", resolution=256, visibility_supersampling=4):
        import mujoco
        self.mj = mujoco
        self.env, self.sim = env, env.sim
        self.model, self.data = self.sim.model._model, self.sim.data._data
        self.instance, self.camera_name, self.resolution = instance, camera_name, resolution
        self.visibility_supersampling = int(visibility_supersampling)
        if self.visibility_supersampling < 1:
            raise ValueError("Visibility supersampling must be positive")
        m = self.model
        prefix = instance + "_"
        self.instance_geoms = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith(prefix)]
        self.visual_geoms = [i for i in self.instance_geoms
                             if m.geom_group[i] == 1 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
        if len(self.visual_geoms) != 1:
            raise ValueError(f"{instance}: require one visual mesh; got {self.visual_geoms}")
        self.geom_id = self.visual_geoms[0]
        self.mesh_id = int(m.geom_dataid[self.geom_id])
        self.material_id = int(m.geom_matid[self.geom_id])
        if self.material_id < 0:
            raise ValueError("Target mesh has no material")
        self.texture_id = int(m.mat_texid[self.material_id, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
        if self.texture_id < 0 or m.tex_type[self.texture_id] != mujoco.mjtTexture.mjTEXTURE_2D:
            raise ValueError("Target requires a 2D RGB texture")
        shared = []
        for geom in range(m.ngeom):
            mat = int(m.geom_matid[geom])
            if geom not in self.instance_geoms and mat >= 0 and self.texture_id in m.mat_texid[mat]:
                shared.append(m.geom(geom).name)
        if shared:
            raise ValueError(f"Refuse shared texture {self.texture_id}; other geoms: {shared}")
        if m.mat_texuniform[self.material_id] or not np.allclose(m.mat_texrepeat[self.material_id], 1):
            raise ValueError("Stage 2 requires native UV mapping with texuniform=false, texrepeat=1")
        tid = self.texture_id
        self.height, self.width = int(m.tex_height[tid]), int(m.tex_width[tid])
        channels = int(m.tex_nchannel[tid])
        if channels != 3:
            raise ValueError(f"RGB texture required, got {channels} channels")
        adr = int(m.tex_adr[tid])
        self._buffer = m.tex_data[adr:adr + self.width * self.height * channels].reshape(self.height, self.width, channels)
        self.original = self._buffer.copy()
        self.camera_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.camera_id < 0:
            raise ValueError(f"Camera not found: {camera_name}")

    def upload(self, rgb_uint8):
        image = np.asarray(rgb_uint8)
        if image.dtype != np.uint8 or image.shape != self.original.shape:
            raise ValueError(f"Expected uint8 texture of shape {self.original.shape}")
        self._buffer[:] = image
        context = self.sim._render_context_offscreen
        context.gl_ctx.make_current()
        # robosuite 1.4.1's wrapper passes its MjModel wrapper to this C API;
        # use the raw official binding instead (no vendored code modification).
        self.mj.mjr_uploadTexture(self.model, context.con, self.texture_id)

    def restore(self):
        self.upload(self.original)

    @contextmanager
    def temporary_texture(self, image):
        saved = self._buffer.copy()
        try:
            self.upload(image)
            yield
        finally:
            self.upload(saved)

    def rgb(self):
        size = self.resolution
        return self.sim.render(size, size, camera_name=self.camera_name)[::-1, ::-1].copy()

    def segmentation(self, scale=1):
        size = self.resolution * scale
        # ID-color rendering makes even negative-alpha gripper debug sites
        # opaque. They are not physical occluders and are invisible in RGB.
        # Exclude sites ONLY in segmentation, never change RGB scene/physics.
        # Actual robot geoms remain present. Any visible decorative overlay is
        # retained in the native black/white photometric response.
        options = self.sim._render_context_offscreen.vopt
        saved = options.sitegroup.copy()
        try:
            options.sitegroup[:] = 0
            return self.sim.render(size, size, camera_name=self.camera_name, segmentation=True)[::-1, ::-1].copy()
        finally:
            options.sitegroup[:] = saved

    def mvp(self):
        m, d, g, c = self.model, self.data, self.geom_id, self.camera_id
        model = np.eye(4, dtype=np.float32)
        model[:3, :3] = d.geom_xmat[g].reshape(3, 3)
        model[:3, 3] = d.geom_xpos[g]
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = d.cam_xmat[c].reshape(3, 3).T
        view[:3, 3] = -view[:3, :3] @ d.cam_xpos[c]
        near, far = m.vis.map.znear * m.stat.extent, m.vis.map.zfar * m.stat.extent
        return perspective_matrix(m.cam_fovy[c], self.resolution, self.resolution, near, far) @ view @ model

    def capture(self):
        """Capture native visibility and a scene-specific affine color response.

        Black/white basis renders transfer native lighting, material, shadows
        and MSAA coverage into detached coefficients, not learned adversarial
        parameters. Re-capture for EVERY state/view. The fixed-function color
        response is an engineering calibration, tested against native rendering
        with nonzero held-fixed patterns as well as the original texture.
        """
        if not np.array_equal(self._buffer, self.original):
            raise RuntimeError("Capture clean context only with the original target texture")
        clean = self.rgb()
        # RGB uses MSAA, whereas an integer ID image reports only one surface.
        # Thin gripper gaps may contain object-color samples even when the
        # coarse ID pixel belongs to the gripper. Keep subpixel visibility,
        # rather than dilating the mask over opaque occluders.
        scale = self.visibility_supersampling
        seg_samples = self.segmentation(scale=scale)
        visible_samples = visible_geom_mask(seg_samples, self.visual_geoms, int(self.mj.mjtObj.mjOBJ_GEOM))
        visible = downsample_visibility(visible_samples, scale)
        seg = seg_samples[scale // 2::scale, scale // 2::scale].copy()
        with self.temporary_texture(np.zeros_like(self.original)):
            black = self.rgb()
        with self.temporary_texture(np.full_like(self.original, 255)):
            white = self.rgb()
        return FrameContext(clean, visible, seg, self.mvp(), black, white, self.camera_name, visible_samples)

    def geometry(self):
        m, mid = self.model, self.mesh_id
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        ta, tn = int(m.mesh_texcoordadr[mid]), int(m.mesh_texcoordnum[mid])
        if ta < 0 or tn == 0:
            raise ValueError("Native mesh has no UV coordinates; no planar fallback allowed")
        # MuJoCo's MSH loader may duplicate every triangle corner. Weld exact
        # coincident positions for shared vertex parameters, but keep UV indices
        # separate so seams remain correct. No fitting/rounding of geometry.
        vertices, inverse = np.unique(m.mesh_vert[va:va + vn], axis=0, return_inverse=True)
        faces = inverse[m.mesh_face[fa:fa + fn]].astype(np.int32)
        return {"vertices": vertices, "faces": faces,
                "uv": m.mesh_texcoord[ta:ta + tn].copy(), "uv_faces": m.mesh_facetexcoord[fa:fa + fn].copy()}

    def metadata(self):
        m = self.model
        return {"instance": self.instance, "geom": m.geom(self.geom_id).name, "geom_id": self.geom_id,
                "body": m.body(int(m.geom_bodyid[self.geom_id])).name, "mesh_id": self.mesh_id,
                "material_id": self.material_id, "texture_id": self.texture_id,
                "texture_shape": list(self.original.shape), "camera": self.camera_name,
                "geometry_source": "compiled_MuJoCo_mesh_and_geom_world_transform", "empirical_offset": [0, 0, 0],
                "light_ambient": m.light_ambient.tolist(), "light_diffuse": m.light_diffuse.tolist(),
                "material_rgba": m.mat_rgba[self.material_id].tolist(),
                "reflectance": float(m.mat_reflectance[self.material_id]),
                "lighting_mode": "native_black_white_gain_with_clean_residual_anchor_per_state_view",
                "segmentation_sites": "excluded_nonphysical_overlays; RGB unchanged",
                "visibility_supersampling": self.visibility_supersampling,
                "shared_texture_users_outside_instance": [], "source_asset_writes": False}


class AlignedRenderer(nn.Module):
    """Per-vertex RGB residuals, UV bake, and differentiable native-aligned FBD.

    Preserve the original UV texture at zero residual; do not approximate it by
    colors sampled only at vertices. Optimization units remain mesh-vertex RGB.
    Native evaluation receives EXACTLY the same baked atlas used for training.
    """
    def __init__(self, target, epsilon=64 / 255, device="cuda"):
        super().__init__()
        import nvdiffrast.torch as dr
        self.dr, self.device, self.epsilon = dr, torch.device(device), float(epsilon)
        self.context = dr.RasterizeCudaContext(device=self.device)
        geometry = target.geometry()
        for key, value in geometry.items():
            dtype = torch.int32 if key in ("faces", "uv_faces") else torch.float32
            self.register_buffer(key, torch.as_tensor(value, dtype=dtype, device=self.device).contiguous())
        self.register_buffer("original", torch.as_tensor(target.original.copy(), device=self.device, dtype=torch.float32)[None] / 255)
        self.adv_noise = nn.Parameter(torch.zeros((len(self.vertices), 3), device=self.device))
        self._prepare_uv_bake()

    def _prepare_uv_bake(self):
        # Expand per-face corners so split UV seams never overwrite vertex IDs.
        face_uv = self.uv[self.uv_faces.long()].reshape(-1, 2)
        uv_clip = torch.cat([2 * face_uv - 1, torch.zeros_like(face_uv[:, :1]), torch.ones_like(face_uv[:, :1])], dim=1)
        triangles = torch.arange(len(face_uv), dtype=torch.int32, device=self.device).reshape(-1, 3)
        rast, _ = self.dr.rasterize(self.context, uv_clip[None].contiguous(), triangles,
                                    resolution=list(self.original.shape[1:3]))
        self.register_buffer("bake_rast", rast)
        self.register_buffer("bake_faces", triangles)

    def baked_texture(self):
        delta = torch.tanh(self.adv_noise) * self.epsilon
        corners = delta[self.faces.long()].reshape(-1, 3)
        texture_delta, _ = self.dr.interpolate(corners[None].contiguous(), self.bake_rast, self.bake_faces)
        atlas_mask = self.bake_rast[..., 3:4] > 0
        return (self.original + texture_delta * atlas_mask).clamp(0, 1)

    def texture_uint8(self):
        return (self.baked_texture()[0].detach().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)

    def raster(self, mvp, resolution):
        matrix = torch.as_tensor(mvp, device=self.device, dtype=torch.float32)
        pos = torch.cat([self.vertices, torch.ones_like(self.vertices[:, :1])], dim=1)
        clip = pos @ matrix.T
        rast, derivatives = self.dr.rasterize(self.context, clip[None].contiguous(), self.faces,
                                              resolution=[resolution, resolution])
        uv, uv_da = self.dr.interpolate(self.uv[None], rast, self.uv_faces, rast_db=derivatives, diff_attrs="all")
        return rast, uv, uv_da

    def render(self, frame):
        size = frame.clean_rgb.shape[0]
        scale = frame.visibility_samples.shape[0] // size
        rast, uv, uv_da = self.raster(frame.mvp, size * scale)
        # Preserve the native pixel's texture-filter footprint while resolving
        # coverage at subpixel sample locations.
        uv_da = uv_da * scale
        # Match MuJoCo's mipmapped minification rather than point-sampling a
        # large atlas onto a ~30-pixel object. Keep the operation differentiable.
        albedo = self.dr.texture(self.baked_texture().contiguous(), uv, uv_da=uv_da,
                                 filter_mode="linear-mipmap-linear", boundary_mode="wrap")
        with torch.no_grad():
            clean_albedo = self.dr.texture(self.original, uv, uv_da=uv_da,
                                           filter_mode="linear-mipmap-linear", boundary_mode="wrap")
        raster_samples = rast[..., 3:4] > 0
        visible_samples = torch.as_tensor(frame.visibility_samples.copy(), device=self.device)[None, ..., None]
        covered = (raster_samples & visible_samples).float()
        def pool(value):
            return torch.nn.functional.avg_pool2d(value.permute(0, 3, 1, 2), scale).permute(0, 2, 3, 1)
        denominator = pool(covered).clamp_min(1 / (scale * scale))
        albedo = pool(albedo * covered) / denominator
        clean_albedo = pool(clean_albedo * covered) / denominator
        to_image = lambda a: torch.as_tensor(a.copy(), device=self.device, dtype=torch.float32)[None] / 255
        clean, black, white = (to_image(x) for x in (frame.clean_rgb, frame.black_rgb, frame.white_rgb))
        direct_foreground = black + (white - black) * albedo
        # The raw renderer's zero-color discrepancy is separately reported.
        # Transfer only the surface-color CHANGE onto the native clean frame;
        # do not let a static raster/filter mismatch become an "attack". Both
        # real nonzero native injection and raw geometry coverage are checked.
        foreground = clean + (white - black) * (albedo - clean_albedo)
        native_mask = torch.as_tensor(frame.visible_mask.copy(), device=self.device)[None, ..., None]
        raster_mask = pool(raster_samples.float()) > 0
        image = compose_visible(foreground, clean, native_mask, raster_mask)
        return image, {"raster_mask": raster_mask, "visible_mask": native_mask, "albedo": albedo,
                       "foreground": foreground, "clean": clean,
                       "uncalibrated_composite": compose_visible(direct_foreground, clean, native_mask, raster_mask)}
