#!/usr/bin/env python3
"""Private E1 build using the existing Noetic workspace ABI. No catkin install.

Inside cbsms_ws_gpu: python3 this_script.py NEW_OUTPUT {cbs,wrapper,test,sanitize}
Each phase refuses to overwrite its completion log. Failed phases should use a
new output directory or explicitly named new attempt, never installed libraries.
"""
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
PHASE = sys.argv[2]
ATTEMPT = sys.argv[3] if len(sys.argv) > 3 else "1"
assert str(OUT).startswith(str(WS / "runs") + "/"), OUT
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
    args = [*result["CXX_DEFINES"], "-I" + str(WS / "src/cbs/include"),
            *result["CXX_INCLUDES"], *result["CXX_FLAGS"]]
    return base, target_dir, args


def run(args, cwd, name):
    commands.append(args)
    print("E1_BUILD", name, flush=True)
    with (OUT / (name + "_attempt" + ATTEMPT + ".log")).open("x") as log:
        subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)


if PHASE == "cbs":
    base, target, args = flags("cbs", "cbs")
    obj = OUT / "bpsam.o"
    run(["/usr/bin/c++", *args, "-c", str(WS / "src/cbs/src/bpsam/bpsam.cpp"),
         "-o", str(obj)], base, "bpsam")
    link = shlex.split((target / "link.txt").read_text())
    link[link.index("-o") + 1] = str(OUT / "libcbs.so")
    link = [str(obj) if a == "CMakeFiles/cbs.dir/src/bpsam/bpsam.cpp.o" else a for a in link]
    run(link, base, "cbs_link")
elif PHASE == "wrapper":
    base, target, args = flags("glim_ros", "glim_ros")
    for name in ["glim_ros", "cbs_bridge", "glim_factor_graph_inspector"]:
        run(["/usr/bin/c++", *args, "-c", str(WS / f"src/glim_ros1/src/glim_ros/{name}.cpp"),
             "-o", str(OUT / (name + ".o"))], base, name)
    link = shlex.split((target / "link.txt").read_text())
    link[link.index("-o") + 1] = str(OUT / "libglim_ros.so")
    for i, arg in enumerate(link):
        for name in ["glim_ros", "cbs_bridge", "glim_factor_graph_inspector"]:
            if arg == f"CMakeFiles/glim_ros.dir/src/glim_ros/{name}.cpp.o":
                link[i] = str(OUT / (name + ".o"))
        if arg.endswith("/libcbs.so"):
            link[i] = str(OUT / "libcbs.so")
    run(link, base, "wrapper_link")
elif PHASE in ["test", "sanitize"]:
    base, _, args = flags("glim_ros", "glim_ros")
    if PHASE == "sanitize":
        args = [a for a in args if not a.startswith("-O")]
        # Match allocation ABI of existing Release GTSAM/Eigen libraries.
        # Eigen changes this default under ASan, creating cross-DSO bad-free.
        args += ["-O1", "-g1", "-DEIGEN_MALLOC_ALREADY_ALIGNED=1", "-no-pie",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    source = WS / "src/glim_ros1/test/cbs_local_graph_linearizer_test.cpp"
    run(["/usr/bin/c++", *args, str(source), "-o", str(OUT / (PHASE + "_attempt" + ATTEMPT)),
         "-L" + str(OUT), "-L" + str(WS / "devel/lib"),
         "-Wl,-rpath," + str(OUT) + ":" + str(WS / "devel/lib"),
         "-lcbs", "-lgtsam_points", "-lgtsam_points_cuda", "-lgtsam", "-lgtsam_unstable",
         "-lspdlog", "-lfmt", "-lgtest_main", "-lgtest", "-lpthread"], base, PHASE + "_build")
else:
    raise ValueError(PHASE)
with (OUT / (PHASE + "_attempt" + ATTEMPT + "_commands.json")).open("x") as f:
    json.dump(commands, f, indent=2)
print("E1_PHASE_COMPLETE", PHASE, flush=True)
