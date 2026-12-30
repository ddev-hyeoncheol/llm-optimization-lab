"""Granite BF16에서 MLX affine 모델을 생성하고 블록별 복원 오차를 측정한다."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def _check_config(directory, bits, group_size):
    config = json.loads((directory / "config.json").read_text())
    quant = config.get("quantization", {})
    if (quant.get("bits"), quant.get("group_size"), quant.get("mode")) != (bits, group_size, "affine"):
        raise ValueError(f"양자화 설정이 다릅니다. {directory}")
    if not any(directory.glob("*.safetensors")):
        raise FileNotFoundError(f"가중치가 없습니다. {directory}")


def quantize_granite(source: Path, destination: Path, bits: int, group_size: int):
    """BF16에서 직접 변환한다. 같은 설정의 기존 결과는 재사용하고 다른 설정이면 중단한다."""
    from mlx_vlm.convert import convert
    from mlx_vlm.utils import load_model

    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "granite" or config.get("dtype") != "bfloat16" or config.get("quantization"):
        raise ValueError("Granite BF16 원본이 필요합니다.")
    if destination.exists() or destination.is_symlink():
        _check_config(destination, bits, group_size)
        print(f"기존 결과 사용 | {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    # 저장과 재로드가 모두 끝난 모델만 최종 경로에 노출한다.
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "model"
        convert(
            hf_path=str(source), mlx_path=str(staging), quantize=True,
            q_bits=bits, q_group_size=group_size, q_mode="affine", quant_method="rtn",
        )
        _check_config(staging, bits, group_size)
        model = load_model(staging, lazy=True)
        if len(model.layers) != config["num_hidden_layers"]:
            raise ValueError("원본과 변환 모델의 레이어 수가 다릅니다.")
        del model
        staging.rename(destination)
    print(f"저장 완료 | {destination}")


def layer_errors(source: Path, destination: Path, bits: int, group_size: int):
    """블록별 7개 투영 행렬의 상대 L2 오차(%)를 반환한다. 설정이나 행렬 크기가 다르면 중단한다."""
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    _check_config(destination, bits, group_size)
    original = load_model(source, lazy=True)
    quantized = load_model(destination, lazy=True)
    results = []
    for i, (base, compressed) in enumerate(zip(original.layers, quantized.layers, strict=True)):
        error_sq = norm_sq = 0.0
        for module, names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                weight = getattr(getattr(base, module), name).weight.astype(mx.float32)
                layer = getattr(getattr(compressed, module), name)
                restored = mx.dequantize(
                    layer.weight, layer.scales, layer.biases, group_size=group_size, bits=bits, mode="affine",
                    dtype=mx.float32,
                )
                if restored.shape != weight.shape:
                    raise ValueError(f"레이어 {i}의 {name} 크기가 다릅니다.")
                # 행렬 크기가 달라도 각 가중치가 한 번씩 반영되도록 제곱합부터 합산한다.
                error_sq += mx.sum(mx.square(restored - weight)).item()
                norm_sq += mx.sum(mx.square(weight)).item()
        if not math.isfinite(error_sq + norm_sq) or norm_sq <= 0:
            raise ValueError(f"레이어 {i}의 오차를 계산할 수 없습니다.")
        results.append(100 * math.sqrt(error_sq / norm_sq))
    return results
