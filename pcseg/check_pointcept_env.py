"""Smoke test for the Pointcept environment: CUDA, torch_scatter, spconv, pointops, PTv3."""

import os

# Windows: let spconv/cumm find the CUDA DLLs
os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin")

import torch

print("torch", torch.__version__, "| cuda", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available"
print(
    "gpu",
    torch.cuda.get_device_name(0),
    "| capability",
    torch.cuda.get_device_capability(0),
)
assert (
    "sm_120" in torch.cuda.get_arch_list()
), "this torch build has no sm_120 (RTX 50) kernels"

from torch_scatter import segment_csr

x = torch.arange(6.0, device="cuda")
print(
    "torch_scatter:", segment_csr(x, torch.tensor([0, 2, 6], device="cuda")).tolist()
)  # [1.0, 14.0

import spconv.pytorch as spconv

coords = torch.unique(
    torch.randint(0, 32, (1000, 3), device="cuda", dtype=torch.int32), dim=0
)
indices = torch.cat(
    [torch.zeros(len(coords), 1, dtype=torch.int32, device="cuda"), coords], 1
)
st = spconv.SparseConvTensor(
    torch.randn(len(coords), 4, device="cuda"), indices, [32, 32, 32], 1
)
print("spconv:", spconv.SubMConv3d(4, 8, 3, indice_key="t").cuda()(st).features.shape)

import pointops # noqa: F401 (needed by `import pointcept.models`)

print("pointops: OK")

from pointcept.models import build_model

model = build_model(
    dict(type="PT-v3m1", in_channels=6, enable_flash=False,
         enc_patch_size=(128,) * 5, dec_patch_size=(128,) * 4)
).cuda()
n = 20_000
out = model(dict(coord=torch.rand(n, 3, device="cuda") * 10,
                 feat=torch.rand(n, 6, device="cuda"),
                 grid_size=0.05,
                 offset=torch.tensor([n], device="cuda")))
print("PTv3:", out.feat.shape)
print("ALL OK")