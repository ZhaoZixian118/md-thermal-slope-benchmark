# Saved as: figure_scripts/render_panel_a1_2lfeA00.pml
# Usage (prefer local mdCATH structure to avoid online fetch drift):
#   pymol -cq figure_scripts/render_panel_a1_2lfeA00.pml -- /path/to/2lfeA00.pdb panel_a1_pymol.png
# If no local PDB is passed, fetches 2lfe and keeps chain A.

python
import sys, os
from pymol import cmd

argv = [a for a in sys.argv[1:] if not a.endswith(".pml") and a != "--"]
pdb_in = argv[0] if len(argv) >= 1 and os.path.exists(argv[0]) else None
png_out = argv[1] if len(argv) >= 2 else "panel_a1_pymol.png"

cmd.reinitialize()
if pdb_in:
    cmd.load(pdb_in, "dom")
else:
    cmd.fetch("2lfe", name="dom", type="cif", async_=0)
    cmd.remove("dom and not chain A")

# Remove solvent/inorganic atoms, keep protein backbone
cmd.remove("solvent or inorganic")
cmd.hide("everything", "all")
cmd.show("cartoon", "dom")

# 2lfeA00 is an all-beta domain (0 helices): cobalt beta-sheets pop crisply inside teal well
cmd.set_color("ncs_sheet", [0.114, 0.306, 0.847])   # #1D4ED8 cobalt
cmd.set_color("ncs_helix", [0.059, 0.463, 0.431])   # #0F766E teal
cmd.set_color("ncs_loop",  [0.278, 0.333, 0.412])   # #475569 slate
cmd.color("ncs_loop",  "dom")
cmd.color("ncs_helix", "dom and ss h")
cmd.color("ncs_sheet", "dom and ss s")

# Nature-grade soft material & crisp lighting
cmd.set("cartoon_fancy_helices", 1)
cmd.set("cartoon_flat_sheets", 1)
cmd.set("cartoon_smooth_loops", 1)
cmd.set("cartoon_oval_width", 0.25)
cmd.set("cartoon_oval_length", 1.35)
cmd.set("specular", 0.24)
cmd.set("shininess", 20.0)
cmd.set("ambient", 0.36)
cmd.set("direct", 0.64)
cmd.set("ray_trace_mode", 1)
cmd.set("ray_trace_gain", 0.14)
cmd.set("ray_shadows", 1)
cmd.set("ray_opaque_background", 0)
cmd.set("antialias", 2)
cmd.set("orthoscopic", 1)

# Tighter framing
cmd.orient("dom")
cmd.zoom("dom", buffer=1.8, complete=1)

cmd.ray(1800, 1800)
cmd.png(png_out, width=1800, height=1800, dpi=600, ray=0)
print(f"[PASS] PyMOL Panel a1 rendered -> {png_out} (source={pdb_in or 'PDB:2LFE chain A'})")
python end
