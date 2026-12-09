"""AB-UPT model for the elasticity problem, built on Noether's ``AnchoredBranchedUPT``.

Noether's core model already supports everything we need (2D positions, arbitrary
domain names, global conditioning via ``data_specs.conditioning_dims``) except one
thing: its geometry branch only passes coordinates to ``SupernodePooling``, although the
pooling layer itself accepts per-point features (``input_features_dim``). We extend the
model (no patching): :class:`GeometryFeatureABUPT` overrides only
``geometry_branch_forward`` to forward ``geometry_features`` (boundary type + normal).

:class:`ElasticityABUPT` is the factory wrapper (same role as Noether's ``AeroABUPT``):
it maps flat batch keys (``{domain}_anchor_position``, ``query_{domain}_position``,
conditioning keys, ``geometry_*``) onto the core model's arguments.
"""

from __future__ import annotations

from typing import Any

import torch
from noether.core.models import Model
from noether.core.schemas.models import AnchorBranchedUPTConfig
from noether.modeling.models.ab_upt import AnchoredBranchedUPT


class GeometryFeatureABUPT(AnchoredBranchedUPT):
    """``AnchoredBranchedUPT`` whose geometry encoder also receives per-point features."""

    def __init__(self, config: AnchorBranchedUPTConfig) -> None:
        super().__init__(config=config)
        self._geometry_features: torch.Tensor | None = None

    @property
    def uses_geometry_features(self) -> bool:
        """Whether the supernode pooling layer was configured with input features."""
        encoder = getattr(self, "encoder", None)
        return encoder is not None and encoder.input_features_dim is not None

    def forward(  # type: ignore[override]
        self, *args: Any, geometry_features: torch.Tensor | None = None, **kwargs: Any
    ) -> tuple[dict[str, torch.Tensor], Any]:
        """Same as the parent forward, plus optional ``geometry_features`` (B*N_geo, F)."""
        if self.uses_geometry_features and geometry_features is None:
            raise ValueError("Model is configured with geometry features but none were given.")
        self._geometry_features = geometry_features if self.uses_geometry_features else None
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._geometry_features = None

    def geometry_branch_forward(
        self,
        geometry_position: torch.Tensor,
        geometry_supernode_idx: torch.Tensor,
        geometry_batch_idx: torch.Tensor,
        condition: torch.Tensor | None,
        geometry_attn_kwargs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Supernode pooling over positions *and* features, then the geometry blocks."""
        encoding: torch.Tensor = self.encoder(
            input_pos=geometry_position,
            supernode_idx=geometry_supernode_idx,
            batch_idx=geometry_batch_idx,
            input_features=self._geometry_features,
        )
        for block in self.geometry_blocks:
            encoding, _ = block(encoding, attn_kwargs=geometry_attn_kwargs, condition=condition)
        return encoding


class ElasticityABUPT(Model):
    """Noether model wrapper around :class:`GeometryFeatureABUPT`.

    Accepted batch keys: ``geometry_position``, ``geometry_supernode_idx``,
    ``geometry_batch_idx``, ``geometry_features``, ``{domain}_anchor_position``,
    ``query_{domain}_position`` and the conditioning keys of ``data_specs``.
    Returns ``{domain}_{field}`` (anchors) and ``query_{domain}_{field}`` (queries).
    """

    def __init__(self, model_config: AnchorBranchedUPTConfig, **kwargs: Any) -> None:
        super().__init__(model_config=model_config, **kwargs)
        self.backbone = GeometryFeatureABUPT(config=model_config)
        self.domain_names = list(model_config.data_specs.domains.keys())
        conditioning = model_config.data_specs.conditioning_dims
        self.conditioning_keys = list(conditioning.keys()) if conditioning else []

    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the backbone on a (possibly query-augmented) batch."""
        anchors = {
            d: batch[f"{d}_anchor_position"]
            for d in self.domain_names
            if f"{d}_anchor_position" in batch
        }
        queries = {
            d: batch[f"query_{d}_position"]
            for d in self.domain_names
            if f"query_{d}_position" in batch
        }
        conditioning = {k: batch[k] for k in self.conditioning_keys if k in batch}
        predictions, _ = self.backbone(
            geometry_position=batch.get("geometry_position"),
            geometry_supernode_idx=batch.get("geometry_supernode_idx"),
            geometry_batch_idx=batch.get("geometry_batch_idx"),
            geometry_features=batch.get("geometry_features"),
            domain_anchor_positions=anchors or None,
            domain_query_positions=queries or None,
            conditioning_inputs=conditioning or None,
        )
        return predictions  # type: ignore[no-any-return]
