"""Blender renderer for Go boards."""

import math
import random
from pathlib import Path

import bpy
import bmesh
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from .board import GoBoard, Position, Stone
from .styles import RenderStyle, Color


class GoBoardRenderer:
    """Renders a Go board to an image using Blender."""

    def __init__(self, board: GoBoard, style: RenderStyle | None = None):
        self.board = board
        self.style = style or RenderStyle.default()
        self._materials: dict[str, bpy.types.Material] = {}

    def _get_grid_dimensions(self) -> tuple[float, float]:
        """Get grid dimensions (width_x, height_y) accounting for aspect ratio."""
        bs = self.style.board
        size = self.board.size
        grid_x = (size - 1) * bs.cell_size
        grid_y = grid_x * bs.aspect_ratio
        return grid_x, grid_y

    def _get_board_dimensions(self) -> tuple[float, float]:
        """Get board dimensions (width_x, height_y) including border."""
        bs = self.style.board
        grid_x, grid_y = self._get_grid_dimensions()
        return grid_x + 2 * bs.border, grid_y + 2 * bs.border

    def render(self, output_path: str | Path) -> None:
        """Render the board to an image file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self._clear_scene()
        self._setup_render_settings(output_path)
        self._create_board()
        self._create_stones()
        self._setup_lighting()
        self._setup_camera()

        bpy.ops.render.render(write_still=True)

    def _clear_scene(self) -> None:
        """Remove all objects from the scene."""
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()

        # Clear materials
        for mat in bpy.data.materials:
            bpy.data.materials.remove(mat)

        self._materials.clear()

    def _setup_render_settings(self, output_path: Path) -> None:
        """Configure render settings."""
        scene = bpy.context.scene
        scene.render.engine = self.style.engine
        scene.render.resolution_x = self.style.resolution[0]
        scene.render.resolution_y = self.style.resolution[1]
        scene.render.filepath = str(output_path)
        scene.render.image_settings.file_format = "PNG"

        if self.style.engine == "CYCLES":
            scene.cycles.samples = self.style.samples
            scene.cycles.use_denoising = True
        elif self.style.engine == "BLENDER_EEVEE":
            scene.eevee.taa_render_samples = self.style.samples

        # Background color
        world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
        scene.world = world
        world.use_nodes = True
        bg_node = world.node_tree.nodes.get("Background")
        if bg_node:
            bg_color = self.style.lighting.background_color
            bg_node.inputs["Color"].default_value = bg_color.as_tuple()

    def _create_material(
        self,
        name: str,
        color: Color,
        roughness: float = 0.5,
        metallic: float = 0.0,
        subsurface: float = 0.0,
    ) -> bpy.types.Material:
        """Create a principled BSDF material."""
        if name in self._materials:
            return self._materials[name]

        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")

        if bsdf:
            bsdf.inputs["Base Color"].default_value = color.as_tuple()
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Metallic"].default_value = metallic
            if subsurface > 0:
                bsdf.inputs["Subsurface Weight"].default_value = subsurface

        self._materials[name] = mat
        return mat

    def _create_wood_material(
        self,
        name: str,
        base_color: Color,
        roughness: float = 0.4,
        grain_scale: float = 0.5,
        grain_intensity: float = 0.3,
        grain_distortion: float = 2.0,
    ) -> bpy.types.Material:
        """Create a procedural wood grain material.

        Uses a wave texture with noise distortion to simulate wood grain patterns.
        """
        if name in self._materials:
            return self._materials[name]

        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links

        # Clear default nodes
        nodes.clear()

        # Create nodes
        node_output = nodes.new(type="ShaderNodeOutputMaterial")
        node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
        node_mix = nodes.new(type="ShaderNodeMixRGB")
        node_wave = nodes.new(type="ShaderNodeTexWave")
        node_noise = nodes.new(type="ShaderNodeTexNoise")
        node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
        node_mapping = nodes.new(type="ShaderNodeMapping")

        # Position nodes for clarity
        node_tex_coord.location = (-800, 0)
        node_mapping.location = (-600, 0)
        node_noise.location = (-400, -150)
        node_wave.location = (-200, 0)
        node_mix.location = (0, 0)
        node_bsdf.location = (200, 0)
        node_output.location = (400, 0)

        # Configure wave texture for wood grain
        node_wave.wave_type = "BANDS"
        node_wave.bands_direction = "Y"  # Grain runs along Y axis
        node_wave.wave_profile = "SAW"
        node_wave.inputs["Scale"].default_value = 5.0 / grain_scale  # Invert so larger scale = finer grain
        node_wave.inputs["Distortion"].default_value = grain_distortion
        node_wave.inputs["Detail"].default_value = 2.0
        node_wave.inputs["Detail Scale"].default_value = 1.0

        # Configure noise for additional variation
        node_noise.inputs["Scale"].default_value = 10.0 / grain_scale
        node_noise.inputs["Detail"].default_value = 4.0

        # Create darker color for grain lines
        dark_factor = 1.0 - grain_intensity
        dark_color = Color(
            base_color.r * dark_factor,
            base_color.g * dark_factor,
            base_color.b * dark_factor,
        )

        # Configure color mix
        node_mix.blend_type = "MIX"
        node_mix.inputs["Color1"].default_value = base_color.as_tuple()
        node_mix.inputs["Color2"].default_value = dark_color.as_tuple()

        # Configure BSDF
        node_bsdf.inputs["Roughness"].default_value = roughness

        # Connect nodes
        links.new(node_tex_coord.outputs["Object"], node_mapping.inputs["Vector"])
        links.new(node_mapping.outputs["Vector"], node_wave.inputs["Vector"])
        links.new(node_mapping.outputs["Vector"], node_noise.inputs["Vector"])
        links.new(node_noise.outputs["Fac"], node_wave.inputs["Phase Offset"])
        links.new(node_wave.outputs["Fac"], node_mix.inputs["Fac"])
        links.new(node_mix.outputs["Color"], node_bsdf.inputs["Base Color"])
        links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])

        self._materials[name] = mat
        return mat

    def _create_board(self) -> None:
        """Create the board geometry."""
        bs = self.style.board
        board_x, board_y = self._get_board_dimensions()

        # Create board mesh
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -bs.thickness / 2))
        board_obj = bpy.context.active_object
        board_obj.name = "Board"
        board_obj.scale = (board_x, board_y, bs.thickness)
        bpy.ops.object.transform_apply(scale=True)

        # Apply material (with or without wood grain)
        if bs.wood_grain:
            board_mat = self._create_wood_material(
                "BoardMaterial",
                bs.color,
                roughness=bs.roughness,
                grain_scale=bs.wood_grain_scale,
                grain_intensity=bs.wood_grain_intensity,
                grain_distortion=bs.wood_grain_distortion,
            )
        else:
            board_mat = self._create_material(
                "BoardMaterial", bs.color, roughness=bs.roughness
            )
        board_obj.data.materials.append(board_mat)

        # Create grid lines
        self._create_grid_lines()

        # Create star points
        self._create_star_points()

    def _create_grid_lines(self) -> None:
        """Create the grid lines on the board."""
        bs = self.style.board
        size = self.board.size
        grid_x, grid_y = self._get_grid_dimensions()
        half_grid_x = grid_x / 2
        half_grid_y = grid_y / 2
        cell_y = bs.cell_size * bs.aspect_ratio

        line_mat = self._create_material("LineMaterial", bs.line_color, roughness=0.8)

        # Create a parent empty for organization
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
        lines_parent = bpy.context.active_object
        lines_parent.name = "GridLines"

        # Vertical lines (run in y direction)
        for i in range(size):
            x_offset = -half_grid_x + i * bs.cell_size
            bpy.ops.mesh.primitive_cube_add(
                size=1, location=(x_offset, 0, bs.line_width / 2)
            )
            v_line = bpy.context.active_object
            v_line.name = f"VLine_{i}"
            v_line.scale = (bs.line_width, grid_y + bs.line_width, bs.line_width)
            v_line.data.materials.append(line_mat)
            v_line.parent = lines_parent

        # Horizontal lines (run in x direction)
        for i in range(size):
            y_offset = -half_grid_y + i * cell_y
            bpy.ops.mesh.primitive_cube_add(
                size=1, location=(0, y_offset, bs.line_width / 2)
            )
            h_line = bpy.context.active_object
            h_line.name = f"HLine_{i}"
            h_line.scale = (grid_x + bs.line_width, bs.line_width, bs.line_width)
            h_line.data.materials.append(line_mat)
            h_line.parent = lines_parent

    def _create_star_points(self) -> None:
        """Create star points (hoshi) on the board."""
        bs = self.style.board

        star_mat = self._create_material(
            "StarPointMaterial", bs.star_point_color, roughness=0.8
        )

        for pos in self.board.star_points():
            world_pos = self._board_to_world(pos)
            bpy.ops.mesh.primitive_cylinder_add(
                radius=bs.star_point_radius,
                depth=bs.line_width,
                location=(world_pos[0], world_pos[1], bs.line_width),
            )
            star = bpy.context.active_object
            star.name = f"StarPoint_{pos.x}_{pos.y}"
            star.data.materials.append(star_mat)

    def _board_to_world(self, pos: Position) -> tuple[float, float, float]:
        """Convert board position to world coordinates."""
        bs = self.style.board
        grid_x, grid_y = self._get_grid_dimensions()
        cell_y = bs.cell_size * bs.aspect_ratio

        x = -grid_x / 2 + pos.x * bs.cell_size
        y = -grid_y / 2 + pos.y * cell_y
        z = 0

        return (x, y, z)

    def _compute_jiggled_positions(self) -> dict[Position, tuple[float, float, float]]:
        """
        Compute world positions for all stones with random jiggle.
        Ensures no stones overlap by checking distances.
        """
        ss = self.style.stones
        bs = self.style.board

        # Set random seed if specified
        if ss.jiggle_seed is not None:
            random.seed(ss.jiggle_seed)

        # Get all stone positions
        stone_positions = list(self.board.stones())
        if not stone_positions:
            return {}

        # Maximum jiggle in world units
        max_jiggle_x = ss.jiggle * bs.cell_size
        max_jiggle_y = ss.jiggle * bs.cell_size * bs.aspect_ratio

        # Minimum allowed distance between stone centers (touching, no overlap)
        min_distance = ss.radius * 2

        # Compute base positions and initial jiggles
        positions: dict[Position, tuple[float, float, float]] = {}
        jiggles: dict[Position, tuple[float, float]] = {}

        for pos, _ in stone_positions:
            base = self._board_to_world(pos)
            # Random jiggle in range [-max, +max]
            jx = random.uniform(-max_jiggle_x, max_jiggle_x)
            jy = random.uniform(-max_jiggle_y, max_jiggle_y)
            jiggles[pos] = (jx, jy)
            positions[pos] = (base[0] + jx, base[1] + jy, base[2])

        # Resolve collisions iteratively
        # For each stone, check neighbors and adjust if too close
        for _ in range(10):  # Max iterations
            adjusted = False
            for pos, _ in stone_positions:
                px, py, pz = positions[pos]

                # Check all other stones
                for other_pos, _ in stone_positions:
                    if other_pos == pos:
                        continue

                    ox, oy, oz = positions[other_pos]
                    dx = px - ox
                    dy = py - oy
                    dist = math.sqrt(dx * dx + dy * dy)

                    if dist < min_distance and dist > 0:
                        # Stones are too close - push them apart
                        overlap = min_distance - dist
                        # Move each stone half the overlap distance
                        nx, ny = dx / dist, dy / dist
                        move = overlap * 0.5 + 0.001

                        positions[pos] = (px + nx * move, py + ny * move, pz)
                        positions[other_pos] = (ox - nx * move, oy - ny * move, oz)
                        adjusted = True

            if not adjusted:
                break

        return positions

    def _create_stones(self) -> None:
        """Create all stones on the board."""
        ss = self.style.stones

        black_mat = self._create_material(
            "BlackStoneMaterial",
            ss.black_color,
            roughness=ss.black_roughness,
            metallic=ss.black_metallic,
        )

        white_mat = self._create_material(
            "WhiteStoneMaterial",
            ss.white_color,
            roughness=ss.white_roughness,
            metallic=ss.white_metallic,
            subsurface=ss.white_subsurface,
        )

        # Compute jiggled positions
        jiggled_positions = self._compute_jiggled_positions()

        # Create parent empty
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
        stones_parent = bpy.context.active_object
        stones_parent.name = "Stones"

        for pos, stone in self.board.stones():
            world_pos = jiggled_positions.get(pos, self._board_to_world(pos))
            stone_obj = self._create_stone_mesh(pos, world_pos)
            stone_obj.parent = stones_parent

            if stone == Stone.BLACK:
                stone_obj.data.materials.append(black_mat)
            else:
                stone_obj.data.materials.append(white_mat)

    def _create_stone_mesh(
        self, pos: Position, world_pos: tuple[float, float, float]
    ) -> bpy.types.Object:
        """Create a single stone mesh based on style."""
        ss = self.style.stones
        z_offset = ss.height / 2

        if ss.shape == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=ss.radius,
                segments=ss.segments,
                ring_count=ss.segments // 2,
                location=(world_pos[0], world_pos[1], ss.radius),
            )
        elif ss.shape == "flat":
            bpy.ops.mesh.primitive_cylinder_add(
                radius=ss.radius,
                depth=ss.height,
                vertices=ss.segments,
                location=(world_pos[0], world_pos[1], z_offset),
            )
            # Add bevel
            obj = bpy.context.active_object
            bevel = obj.modifiers.new(name="Bevel", type="BEVEL")
            bevel.width = ss.bevel
            bevel.segments = 3
        elif ss.shape == "biconvex":
            # Biconvex lens shape (like real Go stones)
            self._create_biconvex_stone(world_pos, ss.radius, ss.height)
        else:  # ellipsoid (default)
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=ss.radius,
                segments=ss.segments,
                ring_count=ss.segments // 2,
                location=(world_pos[0], world_pos[1], z_offset),
            )
            obj = bpy.context.active_object
            obj.scale[2] = ss.height / (ss.radius * 2)
            bpy.ops.object.transform_apply(scale=True)

        stone_obj = bpy.context.active_object
        stone_obj.name = f"Stone_{pos.x}_{pos.y}"

        # Smooth shading
        bpy.ops.object.shade_smooth()

        return stone_obj

    def _create_biconvex_stone(
        self, world_pos: tuple[float, float, float], radius: float, height: float
    ) -> None:
        """Create a biconvex lens-shaped stone."""
        # Create using a sphere and scaling, then applying modifiers
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=radius,
            segments=self.style.stones.segments,
            ring_count=self.style.stones.segments // 2,
            location=(world_pos[0], world_pos[1], height / 2),
        )
        obj = bpy.context.active_object

        # Flatten to create biconvex shape
        obj.scale[2] = height / (radius * 2)
        bpy.ops.object.transform_apply(scale=True)

    def _setup_lighting(self) -> None:
        """Set up scene lighting based on style."""
        ls = self.style.lighting
        board_x, board_y = self._get_board_dimensions()
        board_size = max(board_x, board_y)

        # Set up HDRI environment if specified
        if ls.hdri_path:
            self._setup_hdri_environment(ls.hdri_path, ls.hdri_strength, ls.hdri_rotation)
            # If type is "hdri", use only environment lighting
            if ls.type == "hdri":
                return

        if ls.type == "three_point":
            self._create_three_point_lighting(board_size)
        elif ls.type == "dramatic":
            self._create_dramatic_lighting(board_size)
        elif ls.type == "hdri":
            # HDRI provides environment lighting; add subtle fill for board visibility
            self._create_hdri_fill_lighting(board_size)
        else:
            self._create_three_point_lighting(board_size)

    def _create_three_point_lighting(self, board_size: float) -> None:
        """Create standard three-point lighting."""
        ls = self.style.lighting
        distance = board_size * 0.8

        # Key light
        key_x = distance * math.cos(math.radians(ls.key_light_angle))
        key_y = distance * math.sin(math.radians(ls.key_light_angle))
        key_z = distance * math.tan(math.radians(ls.key_light_elevation))

        bpy.ops.object.light_add(type="AREA", location=(key_x, key_y, key_z))
        key_light = bpy.context.active_object
        key_light.name = "KeyLight"
        key_light.data.energy = ls.key_light_energy
        key_light.data.size = board_size * 0.5
        self._point_at_origin(key_light)

        # Fill light (opposite side, softer)
        bpy.ops.object.light_add(
            type="AREA", location=(-key_x * 0.8, -key_y * 0.8, key_z * 0.7)
        )
        fill_light = bpy.context.active_object
        fill_light.name = "FillLight"
        fill_light.data.energy = ls.fill_light_energy
        fill_light.data.size = board_size * 0.7
        self._point_at_origin(fill_light)

        # Rim light (behind, above)
        bpy.ops.object.light_add(type="AREA", location=(0, distance, key_z * 1.2))
        rim_light = bpy.context.active_object
        rim_light.name = "RimLight"
        rim_light.data.energy = ls.rim_light_energy
        rim_light.data.size = board_size * 0.3
        self._point_at_origin(rim_light)

    def _create_dramatic_lighting(self, board_size: float) -> None:
        """Create dramatic single-source lighting."""
        ls = self.style.lighting
        distance = board_size * 0.6

        # Single strong key light
        bpy.ops.object.light_add(
            type="AREA", location=(distance, -distance * 0.5, distance * 1.5)
        )
        key_light = bpy.context.active_object
        key_light.name = "KeyLight"
        key_light.data.energy = ls.key_light_energy
        key_light.data.size = board_size * 0.3
        self._point_at_origin(key_light)

        # Very subtle fill
        bpy.ops.object.light_add(
            type="AREA", location=(-distance, distance, distance * 0.5)
        )
        fill_light = bpy.context.active_object
        fill_light.name = "FillLight"
        fill_light.data.energy = ls.fill_light_energy
        fill_light.data.size = board_size
        self._point_at_origin(fill_light)

    def _create_hdri_fill_lighting(self, board_size: float) -> None:
        """Create subtle fill lighting to complement HDRI environment."""
        # Very soft overhead area light - just to lift shadows slightly
        # HDRI provides main lighting, this just adds subtle fill
        bpy.ops.object.light_add(
            type="AREA", location=(0, 0, board_size * 1.5)
        )
        fill_light = bpy.context.active_object
        fill_light.name = "HDRIFill"
        fill_light.data.energy = 150  # Very subtle
        fill_light.data.size = board_size * 1.5  # Large, very soft
        fill_light.rotation_euler = (0, 0, 0)  # Point straight down

    def _setup_hdri_environment(
        self, hdri_path: str, strength: float = 1.0, rotation: float = 0.0
    ) -> None:
        """
        Set up an HDRI environment map for realistic lighting and background.

        Args:
            hdri_path: Path to .hdr or .exr file
            strength: Environment light intensity multiplier
            rotation: Z-axis rotation in degrees
        """
        scene = bpy.context.scene
        world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
        scene.world = world
        world.use_nodes = True

        nodes = world.node_tree.nodes
        links = world.node_tree.links

        # Clear existing nodes
        nodes.clear()

        # Create nodes for HDRI setup
        node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
        node_mapping = nodes.new(type="ShaderNodeMapping")
        node_env_tex = nodes.new(type="ShaderNodeTexEnvironment")
        node_background = nodes.new(type="ShaderNodeBackground")
        node_output = nodes.new(type="ShaderNodeOutputWorld")

        # Position nodes for clarity
        node_tex_coord.location = (-800, 300)
        node_mapping.location = (-600, 300)
        node_env_tex.location = (-300, 300)
        node_background.location = (0, 300)
        node_output.location = (200, 300)

        # Load HDRI image
        hdri_image = bpy.data.images.load(hdri_path)
        node_env_tex.image = hdri_image

        # Set rotation (convert degrees to radians)
        node_mapping.inputs["Rotation"].default_value[2] = math.radians(rotation)

        # Set strength
        node_background.inputs["Strength"].default_value = strength

        # Connect nodes
        links.new(node_tex_coord.outputs["Generated"], node_mapping.inputs["Vector"])
        links.new(node_mapping.outputs["Vector"], node_env_tex.inputs["Vector"])
        links.new(node_env_tex.outputs["Color"], node_background.inputs["Color"])
        links.new(node_background.outputs["Background"], node_output.inputs["Surface"])

    def _point_at_origin(self, obj: bpy.types.Object) -> None:
        """Point an object at the origin."""
        direction = (-obj.location[0], -obj.location[1], -obj.location[2])
        rot_z = math.atan2(direction[1], direction[0]) - math.pi / 2
        rot_x = math.atan2(
            math.sqrt(direction[0] ** 2 + direction[1] ** 2), -direction[2]
        )
        obj.rotation_euler = (rot_x, 0, rot_z)

    def _setup_camera(self) -> None:
        """Set up the camera based on style."""
        cs = self.style.camera
        board_x, board_y = self._get_board_dimensions()
        board_size = max(board_x, board_y)

        azimuth_rad = math.radians(cs.azimuth)
        elevation_rad = math.radians(cs.elevation)

        # FOV calculation for perspective camera
        # sensor_width=36mm is Blender default
        fov_rad = 2 * math.atan(36 / (2 * cs.focal_length))

        # Calculate how the board projects onto the image plane at this elevation
        # At low angles, the board's depth extends more in screen space
        if elevation_rad > math.radians(15):
            # Blend between board_size (top-down) and larger (angled)
            projection_factor = 1.0 + (1.0 - math.sin(elevation_rad)) * 0.6
            effective_size = board_size * projection_factor
        else:
            effective_size = board_size * 1.6

        # Padding to prevent clipping
        padding = 1.25

        if cs.view == "orthographic":
            distance = board_size * 2
        else:
            distance = (effective_size / 2) / math.tan(fov_rad / 2) * padding

        x = distance * math.cos(elevation_rad) * math.sin(azimuth_rad)
        y = distance * math.cos(elevation_rad) * math.cos(azimuth_rad)
        z = distance * math.sin(elevation_rad)

        bpy.ops.object.camera_add(location=(x, y, z))
        camera = bpy.context.active_object
        camera.name = "Camera"

        if cs.view == "orthographic":
            camera.data.type = "ORTHO"
            camera.data.ortho_scale = board_size * 1.2
        else:
            camera.data.type = "PERSP"
            camera.data.lens = cs.focal_length

        self._point_at_origin(camera)
        bpy.context.scene.camera = camera

        # Force update of camera matrix_world for accurate projection
        bpy.context.view_layer.update()

    def project_intersections(self) -> list[list[list[float]]]:
        """
        Project all board intersections to 2D screen coordinates.

        Returns:
            A 2D list where result[y][x] = [screen_x, screen_y, visible]
            - screen_x, screen_y: pixel coordinates (0,0 is top-left)
            - visible: 1.0 if the intersection is in front of camera, 0.0 otherwise

        Note: Must be called after render() or after scene is set up.
        """
        scene = bpy.context.scene
        camera = scene.camera

        if camera is None:
            raise RuntimeError("Camera not set up. Call render() first or set up scene.")

        res_x = scene.render.resolution_x
        res_y = scene.render.resolution_y

        result = []
        for y in range(self.board.size):
            row = []
            for x in range(self.board.size):
                pos = Position(x, y)
                world_pos = self._board_to_world(pos)

                # Project to normalized camera coordinates
                co = world_to_camera_view(
                    scene, camera, Vector((world_pos[0], world_pos[1], world_pos[2]))
                )

                # Convert to pixel coordinates
                # co.x and co.y are in [0, 1], co.z is depth (positive = in front)
                screen_x = co.x * res_x
                screen_y = (1.0 - co.y) * res_y  # Flip Y (screen origin is top-left)

                # Check if point is in front of camera and within frame
                visible = 1.0 if co.z > 0 and 0 <= co.x <= 1 and 0 <= co.y <= 1 else 0.0

                row.append([round(screen_x, 2), round(screen_y, 2), visible])
            result.append(row)

        return result

    def render_with_labels(
        self, output_path: str | Path
    ) -> tuple[list[list[list[float]]], dict[Position, tuple[float, float, float]]]:
        """
        Render the board and return projection data.

        Returns:
            Tuple of (screen_coords, jiggled_positions)
            - screen_coords: 2D list of [screen_x, screen_y, visible] per intersection
            - jiggled_positions: dict mapping Position to world coordinates with jiggle
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self._clear_scene()
        self._setup_render_settings(output_path)
        self._create_board()
        self._create_stones()
        self._setup_lighting()
        self._setup_camera()

        # Get projection data before rendering
        screen_coords = self.project_intersections()

        bpy.ops.render.render(write_still=True)

        return screen_coords
