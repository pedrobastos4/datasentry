"""Cores e estilo dos gráficos (skill dataviz, paleta de referência).

Regras seguidas:
- Uma série = uma cor (azul, slot 1). Destaque = azul; contexto = cinza.
- Cores de status (warning/critical) só para severidade, sempre com ícone e texto.
- Texto nunca usa a cor da série: usa as tintas de texto.
- Modo escuro tem cores próprias (não é inversão automática).

Paleta validada com scripts/validate_palette.js da skill (2026-12-13):
azul + cinza de contexto, claro (#257de0, #8a8a8a) e escuro (#338ced, #737373):
separação para daltonismo ΔE 15,6 / 18,4 (alvo >= 8), visão normal 17,6 / 18,6
(piso 15), contraste com o fundo >= 3:1 nos dois modos. O cinza "falha" o piso
de croma por definição: é a cor de contexto, não uma categoria.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    mode: str
    surface: str
    text_primary: str
    text_secondary: str
    grid: str
    axis: str
    accent: str  # série principal (slot 1)
    context: str  # marcas sem destaque
    warning: str
    critical: str
    good: str


LIGHT = Theme(
    mode="light",
    surface="#ffffff",
    text_primary="#191919",
    text_secondary="#666666",
    grid="#e7e7e7",
    axis="#c2c2c2",
    accent="#257de0",
    context="#8a8a8a",
    warning="#fbb315",
    critical="#dc3c3d",
    good="#0aac23",
)

DARK = Theme(
    mode="dark",
    surface="#191919",
    text_primary="#efefef",
    text_secondary="#9c9c9c",
    grid="#303030",
    axis="#474747",
    accent="#338ced",
    context="#737373",
    warning="#fbb315",
    critical="#dc3c3d",
    good="#0aac23",
)

FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Status nunca só pela cor: ícone + palavra.
SEVERITY_LABELS = {"critical": "🔴 critical", "warning": "🟡 warning"}


def theme_for(mode: str | None) -> Theme:
    return DARK if mode == "dark" else LIGHT
