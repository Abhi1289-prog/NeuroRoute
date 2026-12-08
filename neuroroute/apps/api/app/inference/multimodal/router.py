"""Multimodal capability validation and routing."""
from typing import Any, Dict, List

SUPPORTED_MODALITIES = {"text", "image", "audio", "document"}


class MultimodalRouter:
    def validate_and_prepare(
        self,
        modality: str,
        selected_model: Dict[str, Any],
        attachments: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        norm = (modality or "text").lower().strip()
        if norm not in SUPPORTED_MODALITIES:
            raise ValueError(f"Unsupported modality '{modality}'. Supported: {sorted(SUPPORTED_MODALITIES)}.")

        model_mods = set(selected_model.get("modalities") or ["text"])
        if norm not in model_mods:
            raise ValueError(
                f"Selected model '{selected_model.get('model_identifier')}' does not support modality '{norm}'. "
                f"Supported: {sorted(model_mods)}."
            )

        return {
            "modality": norm,
            "validated": True,
            "attachment_count": len(attachments or []),
            "model_modalities": sorted(model_mods),
        }
