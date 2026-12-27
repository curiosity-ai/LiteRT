# Runs a Python process with the ai-edge-litert wheel's XNNPACK restricted to a subset of the x86 features it detected:
#   XNN_ARCH_MASK=0x... gdb -q -batch -x xnn_arch_mask.gdb -ex run --args python3 -I script.py ...
# After xnn_initialize (which initialises XNNPACK's hardware config from cpuinfo) the arch_flags of the static
# hardware_config in libpywrap_litert_common.so (the XNNPACK the wheel's CompiledModel and Interpreter run; it keeps its
# symbol table) are ANDed with $XNN_ARCH_MASK, before any micro-kernel config is initialised, so XNNPACK picks the
# kernels of a CPU with only those features (src/xnnpack/hardware-config.h: bit 0 sse, 4 avx, 5 f16c, 6 fma3, 7 avx2,
# 10 avx512skx, 12 avx512fp16, 21 avx512amxfp16). The kernels run natively, so approximations such as rcpps / rsqrtps
# and the F16C conversions behave exactly as on that hardware.
set breakpoint pending on
set pagination off
set confirm off
python
import gdb, os
mask = int(os.environ["XNN_ARCH_MASK"], 0)
state = {"done": False}
class Init(gdb.Breakpoint):
    def stop(self):
        if state["done"]:
            return False
        FinishPatch(gdb.newest_frame(), internal=True)
        return False
class FinishPatch(gdb.FinishBreakpoint):
    def stop(self):
        flags = gdb.parse_and_eval("*(unsigned long long*)((char*)&'hardware_config' + 8)")
        new = int(flags) & mask
        gdb.execute("set var *(unsigned long long*)((char*)&'hardware_config' + 8) = %d" % new)
        state["done"] = True
        gdb.write("xnn_arch_mask: arch_flags 0x%x -> 0x%x\n" % (int(flags), new))
        return False
Init("xnn_initialize", internal=True)
end
