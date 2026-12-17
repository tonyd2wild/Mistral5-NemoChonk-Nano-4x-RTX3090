import ctypes, glob, mmap, os, sys, time, uuid
import torch
import torch.distributed as dist

# Load libraries
libcuda = ctypes.CDLL("libcuda.so.1")
def _find_lib(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not locate library matching {patterns}")

libnvrtc = ctypes.CDLL(_find_lib([f"{sys.prefix}/lib/**/libnvrtc.so*", "/usr/local/cuda/lib64/libnvrtc.so*", "/usr/lib/**/libnvrtc.so*"]))
libcudart = ctypes.CDLL(_find_lib([f"{sys.prefix}/lib/**/nvidia/cu*/lib/libcudart.so*", f"{sys.prefix}/lib/**/libcudart.so*", "/usr/local/cuda/lib64/libcudart.so*"]))
libc = ctypes.CDLL("libc.so.6")

# C signatures
libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
libc.shm_open.restype = ctypes.c_int
libc.shm_unlink.argtypes = [ctypes.c_char_p]
libc.shm_unlink.restype = ctypes.c_int
libc.ftruncate.argtypes = [ctypes.c_int, ctypes.c_longlong]
libc.ftruncate.restype = ctypes.c_int
libc.close.argtypes = [ctypes.c_int]

libcudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
libcudart.cudaFree.argtypes = [ctypes.c_void_p]
libcudart.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
libcudart.cudaIpcGetMemHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
class IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]
libcudart.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), IpcHandle, ctypes.c_uint]
libcudart.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
libcudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
libcudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
libcudart.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]

libnvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
libnvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
libnvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
libnvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
libnvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
libnvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
libnvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

libcuda.cuModuleLoadDataEx.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
libcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
libcuda.cuLaunchKernel.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
]

CUDA_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned long long uint64_t;

struct __align__(16) u4_t { uint32_t x, y, z, w; };

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    return __uint_as_float(u);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint16_t h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ void add_bf16_u4(u4_t a, u4_t b, u4_t &out) {
    uint16_t *pa = (uint16_t *)&a;
    uint16_t *pb = (uint16_t *)&b;
    uint16_t *po = (uint16_t *)&out;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        po[i] = f32_to_bf16(bf16_to_f32(pa[i]) + bf16_to_f32(pb[i]));
    }
}
__device__ __forceinline__ void st_rel_sys(volatile uint32_t *ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t ld_acq_sys(volatile uint32_t *ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}
__device__ __forceinline__ void st_rel_gpu(volatile uint32_t *ptr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t ld_acq_gpu(volatile uint32_t *ptr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

#define NUM_SLOTS 8
#define MAX_CTAS 16

// 1-leader kernel: lane==0 does cross-pair, lane==1 copies in->ipc_in and ipc_out->out
extern "C" __global__ void allreduce_1leader_bf16(
    const u4_t * __restrict__ inp,
    u4_t * __restrict__ out,
    u4_t * __restrict__ my_ipc_in,
    u4_t * __restrict__ peer_ipc_in,
    u4_t * __restrict__ my_ipc_out,
    u4_t * __restrict__ peer_ipc_out,
    volatile uint32_t * __restrict__ my_nv_flags,
    volatile uint32_t * __restrict__ peer_nv_flags,
    u4_t * __restrict__ host_buf,
    volatile uint32_t * __restrict__ host_flags,
    uint32_t * __restrict__ seq_counters,
    int n_vec,
    int slot_stride_vec,
    int pair_id,
    int lane_id
) {
    int bid = blockIdx.x;
    int gdim = gridDim.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = seq_counters[bid] + 1;
    }
    __syncthreads();
    uint32_t seq = s_seq;
    uint32_t slot = seq & (NUM_SLOTS - 1);

    int chunk = (n_vec + gdim - 1) / gdim;
    int start = bid * chunk;
    int end = start + chunk;
    if (end > n_vec) end = n_vec;

    int slot_off = slot * slot_stride_vec;
    // Flag layout: [slot][2 (0=in, 1=out)][bid]
    int flag_in_idx = (slot * 2 + 0) * MAX_CTAS + bid;
    int flag_out_idx = (slot * 2 + 1) * MAX_CTAS + bid;
    int host_stride_vec = NUM_SLOTS * slot_stride_vec;
    u4_t *my_host = host_buf + pair_id * host_stride_vec + slot_off;
    u4_t *other_host = host_buf + (1 - pair_id) * host_stride_vec + slot_off;
    volatile uint32_t *my_hflag = host_flags + (pair_id * NUM_SLOTS + slot) * MAX_CTAS + bid;
    volatile uint32_t *other_hflag = host_flags + ((1 - pair_id) * NUM_SLOTS + slot) * MAX_CTAS + bid;

    if (lane_id == 1) {
        u4_t *dst = my_ipc_in + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            dst[i] = inp[i];
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_rel_gpu(&peer_nv_flags[flag_in_idx], seq);
            while (ld_acq_gpu(&my_nv_flags[flag_out_idx]) < seq) {}
        }
        __syncthreads();
        u4_t *src = my_ipc_out + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            out[i] = src[i];
        }
    } else {
        if (tid == 0) {
            while (ld_acq_gpu(&my_nv_flags[flag_in_idx]) < seq) {}
        }
        __syncthreads();
        u4_t *pin = peer_ipc_in + slot_off;
        // Cache up to 4 iterations in registers? Even simpler: write pair_sum to my_ipc_out (local VRAM) AND my_host
        u4_t *local_tmp = my_ipc_out + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            u4_t s;
            add_bf16_u4(inp[i], pin[i], s);
            local_tmp[i] = s;
            my_host[i] = s;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_rel_sys(my_hflag, seq);
            while (ld_acq_sys(other_hflag) < seq) {}
        }
        __syncthreads();
        u4_t *pout = peer_ipc_out + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            u4_t tot;
            add_bf16_u4(local_tmp[i], other_host[i], tot);
            out[i] = tot;
            pout[i] = tot;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_rel_gpu(&peer_nv_flags[flag_out_idx], seq);
        }
    }
    if (tid == 0) {
        seq_counters[bid] = seq;
    }
}

// 2-channel kernel: even CTAs handled by lane 0, odd CTAs handled by lane 1
extern "C" __global__ void allreduce_2chan_bf16(
    const u4_t * __restrict__ inp,
    u4_t * __restrict__ out,
    u4_t * __restrict__ my_ipc_in,
    u4_t * __restrict__ peer_ipc_in,
    u4_t * __restrict__ my_ipc_out,
    u4_t * __restrict__ peer_ipc_out,
    volatile uint32_t * __restrict__ my_nv_flags,
    volatile uint32_t * __restrict__ peer_nv_flags,
    u4_t * __restrict__ host_buf,
    volatile uint32_t * __restrict__ host_flags,
    uint32_t * __restrict__ seq_counters,
    int n_vec,
    int slot_stride_vec,
    int pair_id,
    int lane_id
) {
    int bid = blockIdx.x;
    int gdim = gridDim.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = seq_counters[bid] + 1;
    }
    __syncthreads();
    uint32_t seq = s_seq;
    uint32_t slot = seq & (NUM_SLOTS - 1);

    int chunk = (n_vec + gdim - 1) / gdim;
    int start = bid * chunk;
    int end = start + chunk;
    if (end > n_vec) end = n_vec;

    int slot_off = slot * slot_stride_vec;
    int flag_in_idx = (slot * 2 + 0) * MAX_CTAS + bid;
    int flag_out_idx = (slot * 2 + 1) * MAX_CTAS + bid;
    int host_stride_vec = NUM_SLOTS * slot_stride_vec;
    u4_t *my_host = host_buf + pair_id * host_stride_vec + slot_off;
    u4_t *other_host = host_buf + (1 - pair_id) * host_stride_vec + slot_off;
    volatile uint32_t *my_hflag = host_flags + (pair_id * NUM_SLOTS + slot) * MAX_CTAS + bid;
    volatile uint32_t *other_hflag = host_flags + ((1 - pair_id) * NUM_SLOTS + slot) * MAX_CTAS + bid;

    int owner = bid & 1;
    if (lane_id != owner) {
        u4_t *dst = my_ipc_in + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            dst[i] = inp[i];
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_rel_gpu(&peer_nv_flags[flag_in_idx], seq);
            while (ld_acq_gpu(&my_nv_flags[flag_out_idx]) < seq) {}
        }
        __syncthreads();
        u4_t *src = my_ipc_out + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            out[i] = src[i];
        }
    } else {
        if (tid == 0) {
            while (ld_acq_gpu(&my_nv_flags[flag_in_idx]) < seq) {}
        }
        __syncthreads();
        u4_t *pin = peer_ipc_in + slot_off;
        u4_t *local_tmp = my_ipc_out + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            u4_t s;
            add_bf16_u4(inp[i], pin[i], s);
            local_tmp[i] = s;
            my_host[i] = s;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_rel_sys(my_hflag, seq);
            while (ld_acq_sys(other_hflag) < seq) {}
        }
        __syncthreads();
        u4_t *pout = peer_ipc_out + slot_off;
        for (int i = start + tid; i < end; i += bdim) {
            u4_t tot;
            add_bf16_u4(local_tmp[i], other_host[i], tot);
            out[i] = tot;
            pout[i] = tot;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            st_rel_gpu(&peer_nv_flags[flag_out_idx], seq);
        }
    }
    if (tid == 0) {
        seq_counters[bid] = seq;
    }
}
"""

def compile_kernels():
    prog = ctypes.c_void_p()
    res = libnvrtc.nvrtcCreateProgram(ctypes.byref(prog), CUDA_SRC.encode(), b"ar.cu", 0, None, None)
    assert res == 0
    opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=sm_86")
    res = libnvrtc.nvrtcCompileProgram(prog, 1, opts)
    if res != 0:
        sz = ctypes.c_size_t()
        libnvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value)
        libnvrtc.nvrtcGetProgramLog(prog, buf)
        raise RuntimeError(f"NVRTC failed:\n{buf.value.decode()}")
    sz = ctypes.c_size_t()
    libnvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
    cubin = ctypes.create_string_buffer(sz.value)
    libnvrtc.nvrtcGetCUBIN(prog, cubin)
    libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    mod = ctypes.c_void_p()
    assert libcuda.cuModuleLoadDataEx(ctypes.byref(mod), cubin.raw, 0, None, None) == 0
    fn1 = ctypes.c_void_p()
    fn2 = ctypes.c_void_p()
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn1), mod, b"allreduce_1leader_bf16") == 0
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn2), mod, b"allreduce_2chan_bf16") == 0
    return mod, fn1, fn2

def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 4
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    # Force context creation
    _ = torch.empty(1, device=dev)

    # Topology discovery
    peers = [j for j in range(4) if j != rank and torch.cuda.can_device_access_peer(rank, j)]
    assert len(peers) == 1, f"rank {rank} peers={peers}"
    peer = peers[0]
    err = libcudart.cudaDeviceEnablePeerAccess(peer, 0)
    assert err in (0, 704), f"EnablePeerAccess err={err}"

    all_peers = [None] * 4
    dist.all_gather_object(all_peers, (rank, peer))
    pair0 = tuple(sorted([0, all_peers[0][1]]))
    pair_id = 0 if rank in pair0 else 1
    lane_id = 0 if rank < peer else 1

    NUM_SLOTS = 8
    MAX_CTAS = 16
    MAX_BYTES = 512 * 1024
    SLOT_STRIDE_VEC = MAX_BYTES // 16

    # Allocate GPU IPC memory: [in_slots | out_slots | flags]
    ipc_in_bytes = NUM_SLOTS * MAX_BYTES
    ipc_out_bytes = NUM_SLOTS * MAX_BYTES
    ipc_flag_bytes = NUM_SLOTS * 2 * MAX_CTAS * 4
    tot_ipc = ipc_in_bytes + ipc_out_bytes + ipc_flag_bytes
    my_ipc_base = ctypes.c_void_p()
    assert libcudart.cudaMalloc(ctypes.byref(my_ipc_base), tot_ipc) == 0
    assert libcudart.cudaMemset(my_ipc_base, 0, tot_ipc) == 0
    handle = ctypes.create_string_buffer(64)
    assert libcudart.cudaIpcGetMemHandle(handle, my_ipc_base) == 0

    handles = [None] * 4
    dist.all_gather_object(handles, handle.raw)
    peer_ipc_base = ctypes.c_void_p()
    peer_h = IpcHandle.from_buffer_copy(handles[peer])
    assert libcudart.cudaIpcOpenMemHandle(ctypes.byref(peer_ipc_base), peer_h, 1) == 0

    # Shared POSIX host pinned mapped memory
    host_buf_bytes = 2 * NUM_SLOTS * MAX_BYTES
    host_flag_bytes = 2 * NUM_SLOTS * MAX_CTAS * 4
    tot_host = host_buf_bytes + host_flag_bytes
    shm_name = [f"/vllm_ar_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"] if rank == 0 else [None]
    dist.broadcast_object_list(shm_name, src=0)
    shm_b = shm_name[0].encode()
    if rank == 0:
        fd = libc.shm_open(shm_b, os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
        assert fd >= 0
        assert libc.ftruncate(fd, tot_host) == 0
    else:
        fd = -1
    dist.barrier()
    if rank != 0:
        fd = libc.shm_open(shm_b, os.O_RDWR, 0o600)
        assert fd >= 0
    mm = mmap.mmap(fd, tot_host, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    libc.close(fd)
    dist.barrier()
    if rank == 0:
        libc.shm_unlink(shm_b)
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(mm)), 0, tot_host)
    dist.barrier()

    host_ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    # 1 = cudaHostRegisterPortable, 2 = cudaHostRegisterMapped -> 3
    err = libcudart.cudaHostRegister(ctypes.c_void_p(host_ptr), tot_host, 3)
    assert err == 0, f"cudaHostRegister failed: {err}"
    host_dev_ptr = ctypes.c_void_p()
    assert libcudart.cudaHostGetDevicePointer(ctypes.byref(host_dev_ptr), ctypes.c_void_p(host_ptr), 0) == 0

    seq_counters = torch.zeros(MAX_CTAS, dtype=torch.int32, device=dev)
    mod, fn1, fn2 = compile_kernels()

    my_in = my_ipc_base.value
    my_out = my_in + ipc_in_bytes
    my_fl = my_out + ipc_out_bytes
    pe_in = peer_ipc_base.value
    pe_out = pe_in + ipc_in_bytes
    pe_fl = pe_out + ipc_out_bytes
    h_buf = host_dev_ptr.value
    h_fl = h_buf + host_buf_bytes

    def launch(fn, inp, out, gdim):
        n_vec = inp.numel() // 8
        stream = torch.cuda.current_stream(dev).cuda_stream
        a_inp = ctypes.c_void_p(inp.data_ptr())
        a_out = ctypes.c_void_p(out.data_ptr())
        a_mi = ctypes.c_void_p(my_in)
        a_pi = ctypes.c_void_p(pe_in)
        a_mo = ctypes.c_void_p(my_out)
        a_po = ctypes.c_void_p(pe_out)
        a_mf = ctypes.c_void_p(my_fl)
        a_pf = ctypes.c_void_p(pe_fl)
        a_hb = ctypes.c_void_p(h_buf)
        a_hf = ctypes.c_void_p(h_fl)
        a_sc = ctypes.c_void_p(seq_counters.data_ptr())
        a_nv = ctypes.c_int(n_vec)
        a_ss = ctypes.c_int(SLOT_STRIDE_VEC)
        a_pi_id = ctypes.c_int(pair_id)
        a_la_id = ctypes.c_int(lane_id)
        args_tup = (a_inp, a_out, a_mi, a_pi, a_mo, a_po, a_mf, a_pf, a_hb, a_hf, a_sc, a_nv, a_ss, a_pi_id, a_la_id)
        params = (ctypes.c_void_p * 15)(*[ctypes.addressof(x) for x in args_tup])
        res = libcuda.cuLaunchKernel(fn, gdim, 1, 1, 512, 1, 1, 0, ctypes.c_void_p(stream), params, None)
        assert res == 0, f"cuLaunchKernel err={res}"

    # 1. Correctness test (eager + out-of-place + in-place)
    for name, fn, gdim in [("1leader_g1", fn1, 1), ("1leader_g4", fn1, 4), ("2chan_g2", fn2, 2), ("2chan_g4", fn2, 4)]:
        for m in [1, 4, 16, 64]:
            x = torch.randn(m, 3072, dtype=torch.bfloat16, device=dev)
            ref = x.clone()
            dist.all_reduce(ref)
            out = torch.empty_like(x)
            launch(fn, x, out, gdim)
            torch.cuda.synchronize()
            err = (out - ref).abs().max().item()
            assert torch.allclose(out, ref, rtol=3e-2, atol=0.07), f"{name} m={m} err={err}"
            # In-place
            x2 = x.clone()
            launch(fn, x2, x2, gdim)
            torch.cuda.synchronize()
            err2 = (x2 - ref).abs().max().item()
            assert torch.allclose(x2, ref, rtol=3e-2, atol=0.07), f"{name} inplace m={m} err={err2}"
    if rank == 0:
        print("Correctness check PASSED (eager + inplace across M=1,4,16,64)!")

    # 2. CUDA Graph correctness (500 replays with varying input!) + latency benchmark
    for name, fn, gdim in [("1leader_g1", fn1, 1), ("1leader_g4", fn1, 4), ("2chan_g2", fn2, 2), ("2chan_g4", fn2, 4), ("2chan_g8", fn2, 8)]:
        res_str = []
        for m in [1, 4, 16, 64]:
            x = torch.randn(m, 3072, dtype=torch.bfloat16, device=dev)
            out = torch.empty_like(x)
            # Verify CG replay with dynamic values
            g_chk = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_chk):
                launch(fn, x, out, gdim)
            torch.cuda.synchronize()
            for step in range(200):
                x.fill_(float((step % 7) - 3) * 0.25 + rank * 0.1)
                g_chk.replay()
            torch.cuda.synchronize()
            expected = sum(float((199 % 7) - 3) * 0.25 + r * 0.1 for r in range(4))
            assert (out - expected).abs().max().item() < 0.05

            # Timing: 73 calls inside CUDA graph (like 1 decode step)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(73):
                    launch(fn, x, out, gdim)
            torch.cuda.synchronize()
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                g.replay()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) / (30 * 73) * 1e6
            res_str.append(f"[{m}x3072]={us:.1f}us")
        if rank == 0:
            print(f"{name:12s}: " + " ".join(res_str))

    dist.barrier()
    libcudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
    mm.close()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
