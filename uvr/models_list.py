"""Built-in models. MDX-Net parameters come from UVR's official model data."""

_UVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"
_CFG = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/mdx_c_configs"


def _mdx(name, primary, dim_f, dim_t, n_fft, compensate):
    return {"type": "mdx", "url": f"{_UVR}/{name}.onnx", "primary": primary,
            "params": dict(dim_f=dim_f, dim_t=2 ** dim_t, n_fft=n_fft, compensate=compensate)}


PRESETS = {
    "bs_roformer": {
        "type": "bs_roformer",
        "url": f"{_UVR}/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "config": f"{_CFG}/model_bs_roformer_ep_317_sdr_12.9755.yaml",
    },
    "voc_ft": _mdx("UVR-MDX-NET-Voc_FT", "vocals", 3072, 8, 7680, 1.021),
    "inst_hq": _mdx("UVR-MDX-NET-Inst_HQ_4", "instrumental", 2560, 8, 5120, 1.019),
    "karaoke": _mdx("UVR_MDXNET_KARA_2", "backing", 2048, 8, 5120, 1.065),
    "dereverb": _mdx("Reverb_HQ_By_FoxJoy", "reverb", 3072, 9, 6144, 1.035),
}
DEFAULT_PRESET = "bs_roformer"
