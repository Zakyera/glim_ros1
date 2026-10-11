#!/usr/bin/env python3
"""Private E1 continuation. Reuse unchanged CUDA objects; never install."""
import json
import shlex
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
PHASE = sys.argv[2]
ATTEMPT = sys.argv[3] if len(sys.argv) > 3 else "1"
assert str(OUT).startswith(str(WS / "runs") + "/")
OUT.mkdir(parents=True, exist_ok=True)
commands = []

def flags(package, target):
    base = WS / "build" / package
    target_dir = base / "CMakeFiles" / (target + ".dir")
    result = {}
    for line in (target_dir / "flags.make").read_text().splitlines():
        if line.startswith("CXX_") and " = " in line:
            key, value = line.split(" = ", 1)
            result[key] = shlex.split(value)
    args = [*result["CXX_DEFINES"], "-I" + str(WS / "src/gtsam_points/include"),
            "-I" + str(WS / "src/cbs/include"), *result["CXX_INCLUDES"], *result["CXX_FLAGS"]]
    return base, target_dir, args

def run(args, cwd, name):
    commands.append(args)
    print("E1_COMPAT_BUILD", name, flush=True)
    with (OUT / (name + "_attempt" + ATTEMPT + ".log")).open("x") as log:
        subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)

if PHASE in ["gpu", "gpu_ubsan"]:
    base, target, args = flags("gtsam_points", "gtsam_points_cuda")
    if PHASE == "gpu_ubsan":
        args = [a for a in args if not a.startswith("-O")]
        args += ["-O1", "-g1", "-fsanitize=undefined", "-fno-omit-frame-pointer"]
    names = ["cuda/nonlinear_factor_set_gpu", "factors/integrated_vgicp_factor_gpu"]
    objects = {}
    for name in names:
        obj = OUT / (Path(name).name + ".o")
        objects[f"CMakeFiles/gtsam_points_cuda.dir/src/gtsam_points/{name}.cpp.o"] = str(obj)
        run(["/usr/bin/c++", *args, "-c", str(WS / f"src/gtsam_points/src/gtsam_points/{name}.cpp"),
             "-o", str(obj)], base, Path(name).name)
    link = shlex.split((target / "link.txt").read_text())
    lib = OUT / "libgtsam_points_cuda.so.1.2.1"
    assert not lib.exists()
    link[link.index("-o") + 1] = str(lib)
    link = [objects.get(arg, arg) for arg in link]
    if PHASE == "gpu_ubsan":
        link += ["-fsanitize=undefined"]
    run(link, base, "gpu_link")
    for name in ["libgtsam_points_cuda.so", "libgtsam_points_cuda.so.1"]:
        (OUT / name).symlink_to(lib.name)
    # CBS implementation is unchanged from the previous isolated candidate.
    (OUT / "libcbs.so").symlink_to(WS / "runs/glim_local_gpu_batching_e1_20261011/private/libcbs.so")
elif PHASE == "wrapper":
    base, target, args = flags("glim_ros", "glim_ros")
    names = ["glim_ros", "cbs_bridge", "glim_factor_graph_inspector"]
    for name in names:
        run(["/usr/bin/c++", *args, "-c", str(WS / f"src/glim_ros1/src/glim_ros/{name}.cpp"),
             "-o", str(OUT / (name + ".o"))], base, name)
    link = shlex.split((target / "link.txt").read_text())
    link[link.index("-o") + 1] = str(OUT / "libglim_ros.so")
    for i, arg in enumerate(link):
        for name in names:
            if arg == f"CMakeFiles/glim_ros.dir/src/glim_ros/{name}.cpp.o":
                link[i] = str(OUT / (name + ".o"))
        if arg.endswith("/libcbs.so") or "/libgtsam_points_cuda.so" in arg:
            link[i] = str(OUT / ("libcbs.so" if arg.endswith("/libcbs.so") else "libgtsam_points_cuda.so"))
    run(link, base, "wrapper_link")
elif PHASE in ["test", "sanitize", "ubsan", "probe"]:
    base, _, args = flags("glim_ros", "glim_ros")
    if PHASE in ["sanitize", "ubsan"]:
        args = [a for a in args if not a.startswith("-O")]
        args += ["-O1", "-g1", "-DEIGEN_MALLOC_ALREADY_ALIGNED=1", "-no-pie",
                 "-fsanitize=" + ("address,undefined" if PHASE == "sanitize" else "undefined"),
                 "-fno-omit-frame-pointer"]
    name = "cbs_local_gpu_native_probe.cpp" if PHASE == "probe" else "cbs_local_graph_linearizer_test.cpp"
    run(["/usr/bin/c++", *args, str(WS / "src/glim_ros1/test" / name),
         "-o", str(OUT / (PHASE + "_attempt" + ATTEMPT)),
         "-L" + str(OUT), "-L" + str(WS / "devel/lib"),
         "-Wl,-rpath," + str(OUT) + ":" + str(WS / "devel/lib"),
         "-lcbs", "-lgtsam_points", "-lgtsam_points_cuda", "-lgtsam", "-lgtsam_unstable",
         "-lspdlog", "-lfmt", "-lgtest_main", "-lgtest", "-lpthread"], base, PHASE + "_build")
else:
    raise ValueError(PHASE)
with (OUT / (PHASE + "_attempt" + ATTEMPT + "_commands.json")).open("x") as f:
    json.dump(commands, f, indent=2)
print("E1_COMPAT_COMPLETE", PHASE, flush=True)
