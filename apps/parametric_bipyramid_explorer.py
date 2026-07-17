import marimo

__generated_with = "0.23.14"
app = marimo.App(width="wide")

with app.setup(hide_code=True):
    import math

    from geomft.visualize import gen_objs
    import marimo as mo
    import trimesh

    from spb_pipeline.geometry import ParametricBipyramid, topology_cache_info


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Parametric polygonal bipyramid explorer

    This notebook explores a reusable polygonal bipyramid-like geometry. All
    dimensions below are in **nm**; the geometry module itself is unit-agnostic.

    - **Bend** is the total change in centreline tangent from the lower flat end
      to the upper flat end. The centreline is a constant-curvature arc in the
      x-y plane, and its middle remains fixed at the origin.
    - **Twist** is the upper cross-section's rotation relative to the lower
      cross-section about their local centreline tangents. The end rings rotate
      by equal and opposite half-angles, so the middle ring stays unrotated.
    - **Corner truncation** cuts that fraction from both adjacent edges at each
      parent-polygon corner. `0` keeps sharp corners; values must stay below
      `0.5`, where neighbouring cuts would meet.

    The rendered `trimesh` is generated through GeomFT's tetrahedron-to-trimesh
    visualization backend, matching the visualization convention used by the
    fitting viewers in this project.
    """)
    return


@app.cell(hide_code=True)
def _():
    n_edges = mo.ui.dropdown(
        options=[3, 4, 5, 6, 8], value=5, label="parent polygon edges"
    )
    length_nm = mo.ui.slider(
        40.0, 200.0, value=100.0, step=2.0, label="centreline length (nm)"
    )
    radius_nm = mo.ui.slider(
        5.0, 40.0, value=15.0, step=0.5, label="middle radius (nm)"
    )
    end_radius_ratio = mo.ui.slider(
        0.02,
        0.90,
        value=0.20,
        step=0.01,
        label="flat-end / middle radius",
    )
    bend_degrees = mo.ui.slider(
        -120.0, 120.0, value=0.0, step=2.0, label="total bend (degrees)"
    )
    twist_degrees = mo.ui.slider(
        -180.0, 180.0, value=0.0, step=5.0, label="total twist (degrees)"
    )
    corner_truncation = mo.ui.slider(
        0.0, 0.48, value=0.0, step=0.01, label="corner truncation fraction"
    )
    segments_per_half = mo.ui.dropdown(
        options=[4, 8, 12, 16], value=8, label="sweep segments per half"
    )

    mo.vstack(
        (
            mo.hstack((n_edges, length_nm, radius_nm, end_radius_ratio)),
            mo.hstack(
                (
                    bend_degrees,
                    twist_degrees,
                    corner_truncation,
                    segments_per_half,
                )
            ),
        )
    )
    return (
        bend_degrees,
        corner_truncation,
        end_radius_ratio,
        length_nm,
        n_edges,
        radius_nm,
        segments_per_half,
        twist_degrees,
    )


@app.cell(hide_code=True)
def _(
    bend_degrees,
    corner_truncation,
    end_radius_ratio,
    length_nm,
    n_edges,
    radius_nm,
    segments_per_half,
    twist_degrees,
):
    end_radius_nm = radius_nm.value * end_radius_ratio.value
    try:
        model = ParametricBipyramid(
            n_edges=n_edges.value,
            length=length_nm.value,
            radius=radius_nm.value,
            end_radius=end_radius_nm,
            bend_angle=math.radians(bend_degrees.value),
            twist_angle=math.radians(twist_degrees.value),
            corner_truncation=corner_truncation.value,
            segments_per_half=segments_per_half.value,
        )
        mesh = model.to_mesh()
    except (TypeError, ValueError, RuntimeError) as error:
        mo.stop(
            True,
            mo.callout(
                f"The selected parameter combination is invalid: **{error}**",
                kind="danger",
            ),
        )
    return end_radius_nm, mesh, model


@app.cell(hide_code=True)
def _(end_radius_nm, mesh, model):
    cache = topology_cache_info()
    diagnostic_rows = [
        {"diagnostic": "vertices", "value": f"{len(mesh.vertices):,}"},
        {"diagnostic": "triangular faces", "value": f"{len(mesh.faces):,}"},
        {"diagnostic": "watertight", "value": str(mesh.is_watertight)},
        {
            "diagnostic": "consistent winding",
            "value": str(mesh.is_winding_consistent),
        },
        {"diagnostic": "volume", "value": f"{mesh.volume:,.2f} nm³"},
        {"diagnostic": "surface area", "value": f"{mesh.area:,.2f} nm²"},
    ]
    mo.hstack(
        (
            mo.md(
                f"""
                ## Current geometry

                - parent polygon: **{model.n_edges} sides**
                - vertices per ring: **{model.ring_vertex_count}**
                - flat-end radius: **{end_radius_nm:.2f} nm**
                - axial rings: **{model.ring_count}**
                - GeomFT tetrahedra: **{(model.ring_count - 1) * model.ring_vertex_count * 3:,}**
                - topology cache: **{cache.hits} hits / {cache.misses} misses / {cache.currsize} entries**
                """
            ),
            mo.ui.table(diagnostic_rows, selection=None),
        ),
        widths=(2, 3),
    )
    return


@app.cell(hide_code=True)
def _(model):
    geomft_objects = model.to_geomft(density=1.0)
    rendered_mesh = gen_objs(geomft_objects, backend="trimesh")
    rendered_mesh.visual.face_colors = [212, 167, 44, 255]
    scene = trimesh.Scene()
    scene.add_geometry(rendered_mesh, node_name="parametric_bipyramid")
    scene.background = [248, 248, 246, 255]
    mo.vstack(
        (
            mo.md("## Interactive GeomFT/trimesh rendering"),
            scene.show(viewer="marimo"),
        )
    )
    return


if __name__ == "__main__":
    app.run()
