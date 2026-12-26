"""SteelCast Analytics — Pipeline Executivo de Siderurgia & Aciaria.

Auditoria analítica vetorizada (PEP 8) de 500 linhas siderúrgicas
(BOF/EAF/Lingotamento/Laminação) segundo referências Worldsteel, IABr,
ISO 50001 e mecanismo de carbono CBAM, com gráficos Seaborn (300 DPI) e
Plotly Dark interativo via CDN respondendo às 3 perguntas críticas (Q1–Q3).

Execução:
    python pipeline_steel_metallurgy_analytics.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import seaborn as sns  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs_steelcast"
DATASET_PATH = BASE_DIR / "dataset_siderurgia_aciaria_steelcast.csv"
RANDOM_SEED = 42

# Metas globais Worldsteel / IABr / ISO 50001 / CBAM
TARGET_METALLIC_YIELD_PCT = 92.0
CRITICAL_METALLIC_YIELD_PCT = 88.0
TARGET_ENERGY_GJ_PER_TON = 18.5
CRITICAL_ENERGY_GJ_PER_TON = 21.5
TARGET_CARBON_TCO2_PER_TON = 1.45
CRITICAL_CARBON_TCO2_PER_TON = 1.85

TIER_YIELD_ELITE = "Worldsteel Elite"
TIER_YIELD_WARN = "Desvio Moderado"
TIER_YIELD_CRIT = "Perda Crítica"

TIER_ENERGY_ELITE = "1º Quartil ISO 50001"
TIER_ENERGY_WARN = "Atenção Térmica"
TIER_ENERGY_CRIT = "Ineficiência Crítica"

TIER_CARBON_OK = "Aço Verde / CBAM OK"
TIER_CARBON_WARN = "Transição Carbono"
TIER_CARBON_CRIT = "Exposição Crítica CBAM"

TRUE_TOKENS = frozenset({"sim", "s", "true", "1", "yes"})
FALSE_TOKENS = frozenset({"nao", "não", "n", "false", "0", "no"})

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "line_id",
    "hub",
    "product_line",
    "has_l2_apc_twin",
    "annual_output_kt",
    "metallic_yield_pct",
    "energy_intensity_gj_t",
    "carbon_intensity_tco2_t",
    "off_grade_rate_pct",
    "scrap_charge_pct",
    "yield_loss_brl",
    "energy_loss_brl",
    "carbon_quality_loss_brl",
    "total_annual_loss_brl",
    "yield_status",
    "energy_status",
    "carbon_status",
)


@dataclass(frozen=True)
class HubProfile:
    """Configuração operacional determinística de cada polo siderúrgico."""

    name: str
    lines: int
    l2_apc_prob: float
    loss_multiplier: float


@dataclass(frozen=True)
class ProductProfile:
    """Configuração de peso e exposição financeira por linha de aço."""

    name: str
    weight: float
    loss_multiplier: float


@dataclass(frozen=True)
class AciariaPlanConfig:
    """Parâmetros CAPEX das 3 alavancas do Plano Aciaria 4.0."""

    l2_apc_twin_capex_brl: float = 68_000_000.0
    thermal_iso50001_capex_brl: float = 52_000_000.0
    charge_cbam_capex_brl: float = 40_000_000.0


HUB_PROFILES: Tuple[HubProfile, ...] = (
    HubProfile("Polo Vale do Aço & Minas Gerais (MG)", 130, 0.14, 1.24),
    HubProfile("Polo Vale do Paraíba & Sul Fluminense (RJ)", 115, 0.26, 1.12),
    HubProfile("Polo Baixada Santista & Cubatão (SP)", 95, 0.45, 0.98),
    HubProfile("Polo Grande Vitória & Tubarão (ES)", 85, 0.62, 0.90),
    HubProfile("Polo Pecém & Porto do Ceará (CE)", 75, 0.90, 0.82),
)

PRODUCT_PROFILES: Tuple[ProductProfile, ...] = (
    ProductProfile(
        "Bobinas Laminadas a Quente (BQ / Hot-Rolled Coil)", 0.32, 1.38
    ),
    ProductProfile("Placas de Aço Carbono (Slabs Exportação)", 0.28, 1.22),
    ProductProfile("Vergalhões & Aços Longos (CA-50 Construção)", 0.16, 0.92),
    ProductProfile("Bobinas Galvanizadas Automotivas (HDG Exposed)", 0.13, 0.78),
    ProductProfile(
        "Aços Especiais & Ligas Inoxidáveis (Benchmark EAF)", 0.11, 0.58
    ),
)


def parse_bool_flag(series: pd.Series) -> np.ndarray:
    """Converte com segurança flags bool, 0/1 ou Sim/Não para ndarray bool."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.to_numpy(dtype=float) != 0

    normalized = series.astype(str).str.strip().str.lower()
    invalid = sorted(set(normalized.unique()) - TRUE_TOKENS - FALSE_TOKENS)
    if invalid:
        bad = ", ".join(invalid)
        raise ValueError(f"Valores booleanos inválidos em flag: {bad}")
    return normalized.isin(TRUE_TOKENS).to_numpy(dtype=bool)


def classify_metallic_yield(yield_pct: float) -> str:
    """Regra 1 (Worldsteel): classifica rendimento metálico da aciaria."""
    if yield_pct >= TARGET_METALLIC_YIELD_PCT:
        return TIER_YIELD_ELITE
    if yield_pct >= CRITICAL_METALLIC_YIELD_PCT:
        return TIER_YIELD_WARN
    return TIER_YIELD_CRIT


def classify_energy_intensity(energy_gj: float) -> str:
    """Regra 2 (ISO 50001): classifica intensidade energética em GJ/t."""
    if energy_gj <= TARGET_ENERGY_GJ_PER_TON:
        return TIER_ENERGY_ELITE
    if energy_gj <= CRITICAL_ENERGY_GJ_PER_TON:
        return TIER_ENERGY_WARN
    return TIER_ENERGY_CRIT


def classify_carbon_intensity(carbon_tco2: float) -> str:
    """Regra 3 (IABr / CBAM): classifica exposição de carbono em tCO2/t."""
    if carbon_tco2 <= TARGET_CARBON_TCO2_PER_TON:
        return TIER_CARBON_OK
    if carbon_tco2 <= CRITICAL_CARBON_TCO2_PER_TON:
        return TIER_CARBON_WARN
    return TIER_CARBON_CRIT


def classify_metallic_yield_tiers(
    values: pd.Series | np.ndarray,
) -> np.ndarray:
    """Classificador vetorizado de rendimento metálico (Worldsteel)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr >= TARGET_METALLIC_YIELD_PCT, arr >= CRITICAL_METALLIC_YIELD_PCT],
        [TIER_YIELD_ELITE, TIER_YIELD_WARN],
        default=TIER_YIELD_CRIT,
    )


def classify_energy_intensity_tiers(
    values: pd.Series | np.ndarray,
) -> np.ndarray:
    """Classificador vetorizado de intensidade energética (ISO 50001)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr <= TARGET_ENERGY_GJ_PER_TON, arr <= CRITICAL_ENERGY_GJ_PER_TON],
        [TIER_ENERGY_ELITE, TIER_ENERGY_WARN],
        default=TIER_ENERGY_CRIT,
    )


def classify_carbon_intensity_tiers(
    values: pd.Series | np.ndarray,
) -> np.ndarray:
    """Classificador vetorizado de intensidade de carbono (IABr / CBAM)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr <= TARGET_CARBON_TCO2_PER_TON, arr <= CRITICAL_CARBON_TCO2_PER_TON],
        [TIER_CARBON_OK, TIER_CARBON_WARN],
        default=TIER_CARBON_CRIT,
    )


def _validate_schema(df: pd.DataFrame) -> None:
    """Valida presença das 17 colunas canônicas do schema SteelCast."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        cols_str = ", ".join(missing)
        raise ValueError(f"Colunas obrigatórias ausentes: {cols_str}")


def build_steel_dataset(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Gera base sintética determinística e vetorizada de 500 linhas."""
    rng = np.random.default_rng(seed)

    hub_names = np.repeat([h.name for h in HUB_PROFILES], [h.lines for h in HUB_PROFILES])
    hub_probs = np.repeat([h.l2_apc_prob for h in HUB_PROFILES], [h.lines for h in HUB_PROFILES])
    hub_mult = np.repeat(
        [h.loss_multiplier for h in HUB_PROFILES], [h.lines for h in HUB_PROFILES]
    )
    n_rows = len(hub_names)

    p_names = np.array([p.name for p in PRODUCT_PROFILES], dtype=object)
    p_weights = np.array([p.weight for p in PRODUCT_PROFILES], dtype=float)
    p_weights = p_weights / p_weights.sum()
    p_mult = np.array([p.loss_multiplier for p in PRODUCT_PROFILES], dtype=float)

    pi = rng.choice(len(PRODUCT_PROFILES), size=n_rows, p=p_weights)
    has_l2 = rng.random(n_rows) < hub_probs
    output_kt = np.round(rng.uniform(145.0, 260.0, size=n_rows), 1)

    metallic_yield = np.round(
        np.where(
            has_l2,
            rng.uniform(93.1, 96.5, n_rows),
            rng.uniform(82.4, 88.6, n_rows),
        ),
        1,
    )
    energy_gj = np.round(
        np.where(
            has_l2,
            rng.uniform(15.8, 18.2, n_rows),
            rng.uniform(20.4, 25.8, n_rows),
        ),
        1,
    )
    carbon_tco2 = np.round(
        np.where(
            has_l2,
            rng.uniform(1.12, 1.42, n_rows),
            rng.uniform(1.78, 2.34, n_rows),
        ),
        2,
    )
    off_grade_pct = np.round(
        np.where(
            has_l2,
            rng.uniform(0.6, 1.7, n_rows),
            rng.uniform(3.8, 8.2, n_rows),
        ),
        1,
    )
    scrap_pct = np.round(
        np.where(
            has_l2,
            rng.uniform(38.0, 54.0, n_rows),
            rng.uniform(14.0, 26.0, n_rows),
        ),
        1,
    )

    scale = (output_kt / 200.0) * hub_mult * p_mult[pi]
    yield_gap = np.maximum(0.5, 93.0 - metallic_yield)
    energy_gap = np.maximum(0.5, energy_gj - 18.0)
    carbon_gap = np.maximum(0.15, carbon_tco2 - 1.40)

    yield_loss = np.round(
        np.where(
            has_l2,
            rng.uniform(155_000, 270_000, n_rows) * scale,
            (
                1_420_000
                + yield_gap * 128_000
                + rng.uniform(0, 260_000, n_rows)
            )
            * scale,
        )
    ).astype(np.int64)
    energy_loss = np.round(
        np.where(
            has_l2,
            rng.uniform(130_000, 225_000, n_rows) * scale,
            (
                1_150_000
                + energy_gap * 145_000
                + rng.uniform(0, 210_000, n_rows)
            )
            * scale,
        )
    ).astype(np.int64)
    carbon_loss = np.round(
        np.where(
            has_l2,
            rng.uniform(95_000, 170_000, n_rows) * scale,
            (
                860_000
                + carbon_gap * 780_000
                + off_grade_pct * 55_000
                + rng.uniform(0, 170_000, n_rows)
            )
            * scale,
        )
    ).astype(np.int64)

    line_ids = [f"STL-{12001 + i}" for i in range(n_rows)]
    return pd.DataFrame(
        {
            "line_id": line_ids,
            "hub": hub_names,
            "product_line": p_names[pi],
            "has_l2_apc_twin": has_l2.astype(bool),
            "annual_output_kt": output_kt,
            "metallic_yield_pct": metallic_yield,
            "energy_intensity_gj_t": energy_gj,
            "carbon_intensity_tco2_t": carbon_tco2,
            "off_grade_rate_pct": off_grade_pct,
            "scrap_charge_pct": scrap_pct,
            "yield_loss_brl": yield_loss,
            "energy_loss_brl": energy_loss,
            "carbon_quality_loss_brl": carbon_loss,
            "total_annual_loss_brl": yield_loss + energy_loss + carbon_loss,
            "yield_status": classify_metallic_yield_tiers(metallic_yield),
            "energy_status": classify_energy_intensity_tiers(energy_gj),
            "carbon_status": classify_carbon_intensity_tiers(carbon_tco2),
        }
    )


def load_or_generate_dataset(
    csv_path: Path = DATASET_PATH, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Carrega CSV calibrado sem sobrescrevê-lo, ou gera base sintética."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path)
        _validate_schema(df)
        return df
    return build_steel_dataset(seed=seed)


def compute_executive_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Calcula KPIs executivos consolidados do baseline auditado."""
    _validate_schema(df)
    has_l2 = parse_bool_flag(df["has_l2_apc_twin"])
    total_loss = float(df["total_annual_loss_brl"].sum())

    return {
        "n_lines": int(len(df)),
        "annual_output_kt": round(float(df["annual_output_kt"].sum()), 1),
        "total_annual_loss_brl": round(total_loss),
        "yield_loss_brl": round(float(df["yield_loss_brl"].sum())),
        "energy_loss_brl": round(float(df["energy_loss_brl"].sum())),
        "carbon_quality_loss_brl": round(
            float(df["carbon_quality_loss_brl"].sum())
        ),
        "mean_yield_pct": round(float(df["metallic_yield_pct"].mean()), 1),
        "critical_yield_count": int(
            (df["metallic_yield_pct"] < CRITICAL_METALLIC_YIELD_PCT).sum()
        ),
        "critical_yield_pct": round(
            float(
                (df["metallic_yield_pct"] < CRITICAL_METALLIC_YIELD_PCT).mean()
                * 100.0
            ),
            1,
        ),
        "mean_energy_gj": round(float(df["energy_intensity_gj_t"].mean()), 1),
        "critical_energy_count": int(
            (df["energy_intensity_gj_t"] > CRITICAL_ENERGY_GJ_PER_TON).sum()
        ),
        "mean_carbon_tco2": round(
            float(df["carbon_intensity_tco2_t"].mean()), 2
        ),
        "critical_carbon_count": int(
            (df["carbon_intensity_tco2_t"] > CRITICAL_CARBON_TCO2_PER_TON).sum()
        ),
        "l2_apc_lines": int(has_l2.sum()),
        "l2_apc_coverage_pct": round(float(has_l2.mean() * 100.0), 1),
    }


def _aggregate_losses(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Agrega perdas anuais e participação Pareto por dimensão."""
    total_loss = float(df["total_annual_loss_brl"].sum())
    tmp = df.copy()
    tmp["_l2"] = parse_bool_flag(tmp["has_l2_apc_twin"]).astype(float)
    agg = (
        tmp.groupby(group_col, as_index=False)
        .agg(
            linhas=("line_id", "count"),
            l2_apc_pct=("_l2", lambda s: float(s.mean() * 100.0)),
            rendimento_medio_pct=("metallic_yield_pct", "mean"),
            energia_media_gj=("energy_intensity_gj_t", "mean"),
            perda_total_brl=("total_annual_loss_brl", "sum"),
        )
        .sort_values("perda_total_brl", ascending=False)
        .reset_index(drop=True)
    )
    agg["share_pct"] = (
        (agg["perda_total_brl"] / total_loss) * 100.0 if total_loss else 0.0
    )
    return agg


def responder_pergunta_1(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Q1: Concentração Pareto das perdas por polo e linha de aço."""
    _validate_schema(df)
    return {
        "by_hub": _aggregate_losses(df, "hub"),
        "by_product": _aggregate_losses(df, "product_line"),
    }


def responder_pergunta_2(df: pd.DataFrame) -> Dict[str, float]:
    """Q2: Gap causal L2 APC + Digital Twin vs. Operação Manual / Legado."""
    _validate_schema(df)
    has_l2 = parse_bool_flag(df["has_l2_apc_twin"])
    l2_df = df[has_l2]
    leg_df = df[~has_l2]

    l2_loss = float(l2_df["total_annual_loss_brl"].mean())
    leg_loss = float(leg_df["total_annual_loss_brl"].mean())

    return {
        "l2_lines": int(len(l2_df)),
        "legacy_lines": int(len(leg_df)),
        "l2_yield_pct": round(float(l2_df["metallic_yield_pct"].mean()), 1),
        "legacy_yield_pct": round(
            float(leg_df["metallic_yield_pct"].mean()), 1
        ),
        "l2_energy_gj": round(float(l2_df["energy_intensity_gj_t"].mean()), 1),
        "legacy_energy_gj": round(
            float(leg_df["energy_intensity_gj_t"].mean()), 1
        ),
        "l2_carbon_tco2": round(
            float(l2_df["carbon_intensity_tco2_t"].mean()), 2
        ),
        "legacy_carbon_tco2": round(
            float(leg_df["carbon_intensity_tco2_t"].mean()), 2
        ),
        "l2_avg_loss_brl": round(l2_loss),
        "legacy_avg_loss_brl": round(leg_loss),
        "legacy_loss_multiplier": round(leg_loss / l2_loss, 1),
    }


def simulate_aciaria_4_0(
    df: pd.DataFrame,
    config: AciariaPlanConfig = AciariaPlanConfig(),
) -> Dict[str, Any]:
    """Q3: Simulação vetorizada do Plano Aciaria 4.0 (CAPEX R$ 160,0M)."""
    _validate_schema(df)

    is_legacy = ~parse_bool_flag(df["has_l2_apc_twin"])
    yield_pct = df["metallic_yield_pct"].to_numpy(dtype=float).copy()
    energy_gj = df["energy_intensity_gj_t"].to_numpy(dtype=float).copy()
    carbon_tco2 = df["carbon_intensity_tco2_t"].to_numpy(dtype=float).copy()

    y_loss = df["yield_loss_brl"].to_numpy(dtype=float)
    e_loss = df["energy_loss_brl"].to_numpy(dtype=float)
    c_loss = df["carbon_quality_loss_brl"].to_numpy(dtype=float)

    # Alavanca 1: L2 APC + Digital Twin BOF/EAF
    yield_pct = np.where(
        is_legacy, np.clip(yield_pct + 7.5, 89.5, 96.8), yield_pct
    )
    sav_yield = float(np.where(is_legacy, y_loss * 0.78, 0.0).sum())

    # Alavanca 2: Recuperação Térmica & Fornos ISO 50001
    energy_gj = np.where(
        is_legacy, np.clip(energy_gj - 5.5, 15.8, 20.5), energy_gj
    )
    sav_energy = float(np.where(is_legacy, e_loss * 0.78, 0.0).sum())

    # Alavanca 3: Carga Metálica & Descarbonização CBAM
    carbon_tco2 = np.where(
        is_legacy, np.clip(carbon_tco2 - 0.65, 1.10, 1.65), carbon_tco2
    )
    sav_carbon = float(np.where(is_legacy, c_loss * 0.80, 0.0).sum())

    total_capex = (
        config.l2_apc_twin_capex_brl
        + config.thermal_iso50001_capex_brl
        + config.charge_cbam_capex_brl
    )
    gross_savings = sav_yield + sav_energy + sav_carbon
    net_gain = gross_savings - total_capex

    return {
        "impacted_lines": int(is_legacy.sum()),
        "projected_yield_pct": round(float(yield_pct.mean()), 1),
        "projected_energy_gj": round(float(energy_gj.mean()), 1),
        "projected_carbon_tco2": round(float(carbon_tco2.mean()), 2),
        "projected_critical_yield_count": int(
            (yield_pct < CRITICAL_METALLIC_YIELD_PCT).sum()
        ),
        "total_capex_brl": round(total_capex),
        "gross_savings_brl": round(gross_savings),
        "net_year1_gain_brl": round(net_gain),
        "net_roi_multiple": round(
            net_gain / total_capex if total_capex > 0 else 0.0, 2
        ),
        "payback_months": round(
            (total_capex / gross_savings) * 12.0 if gross_savings > 0 else 0.0,
            1,
        ),
    }


def export_visual_reports(
    df: pd.DataFrame, out_dir: Path = OUTPUT_DIR
) -> Tuple[Path, Path]:
    """Gera gráfico Pareto Seaborn (300 DPI) e matriz Plotly Dark CDN."""
    _validate_schema(df)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    hub_agg = responder_pergunta_1(df)["by_hub"].copy()
    hub_agg["loss_m"] = hub_agg["perda_total_brl"] / 1e6
    top2_share = float(hub_agg["share_pct"].iloc[:2].sum())
    top2_m = float(hub_agg["loss_m"].iloc[:2].sum())

    png_path = out / "steelcast_q1_pareto_polos.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=hub_agg,
        y="hub",
        x="loss_m",
        hue="hub",
        palette="rocket",
        legend=False,
        ax=ax,
    )
    max_val = float(hub_agg["loss_m"].max())
    ax.set_xlim(0, max_val * 1.28)
    for idx, row in hub_agg.iterrows():
        ax.text(
            row["loss_m"] + max_val * 0.015,
            idx,
            f"R$ {row['loss_m']:,.1f}M ({row['share_pct']:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_title(
        "SteelCast (Q1) — Perda Operacional Evitável por Polo Siderúrgico "
        "(R$ M/ano)",
        fontsize=13,
        fontweight="bold",
        pad=24,
    )
    ax.text(
        0.5,
        1.02,
        f"Pareto: Top 2 polos concentram {top2_share:.1f}% "
        f"(R$ {top2_m:,.1f}M) das perdas anuais",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    ax.set_xlabel("Perda Evitável Anual (R$ Milhões)", fontsize=11)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9.5)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    df_plot = df.copy()
    df_plot["control_regime"] = np.where(
        parse_bool_flag(df_plot["has_l2_apc_twin"]),
        "L2 APC + Digital Twin",
        "Operação Manual / Legado",
    )
    html_path = out / "steelcast_q2_matriz_causal_interativa.html"
    scatter = px.scatter(
        df_plot,
        x="energy_intensity_gj_t",
        y="metallic_yield_pct",
        color="control_regime",
        size="total_annual_loss_brl",
        hover_name="line_id",
        hover_data={
            "hub": True,
            "product_line": True,
            "carbon_intensity_tco2_t": ":.2f",
            "yield_status": True,
            "total_annual_loss_brl": ":,.0f",
        },
        color_discrete_map={
            "L2 APC + Digital Twin": "#10b981",
            "Operação Manual / Legado": "#f43f5e",
        },
        title=(
            "SteelCast (Q2) — Intensidade Energética (GJ/t) × "
            "Rendimento Metálico (%)"
        ),
        labels={
            "energy_intensity_gj_t": "Intensidade Energética (GJ/t)",
            "metallic_yield_pct": "Rendimento Metálico (%)",
            "control_regime": "Regime de Controle",
            "total_annual_loss_brl": "Perda Anual (R$)",
        },
        template="plotly_dark",
    )
    scatter.add_vline(
        x=TARGET_ENERGY_GJ_PER_TON,
        line_dash="dash",
        line_color="#10b981",
        annotation_text="Meta ISO 50001 <= 18,5 GJ/t",
        annotation_position="top left",
    )
    scatter.add_hline(
        y=TARGET_METALLIC_YIELD_PCT,
        line_dash="dash",
        line_color="#38bdf8",
        annotation_text="Meta Worldsteel >= 92,0%",
        annotation_position="bottom right",
    )
    scatter.update_layout(
        margin={"l": 60, "r": 40, "t": 70, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
    )
    scatter.write_html(str(html_path), include_plotlyjs="cdn")
    return png_path, html_path


def _configure_stdout_utf8() -> None:
    """Garante saída UTF-8 segura em consoles Windows."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")


def run_pipeline(
    csv_path: Path = DATASET_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Executa o pipeline completo SteelCast preservando o CSV calibrado."""
    _configure_stdout_utf8()

    df = load_or_generate_dataset(csv_path=csv_path)
    kpis = compute_executive_kpis(df)
    q1 = responder_pergunta_1(df)
    q2 = responder_pergunta_2(df)
    sim = simulate_aciaria_4_0(df, AciariaPlanConfig())
    artifacts = export_visual_reports(df, out_dir=output_dir)

    by_hub = q1["by_hub"]
    by_prod = q1["by_product"]

    print("=" * 80)
    print(
        "STEELCAST ANALYTICS — SIDERURGIA, RENDIMENTO METÁLICO & CBAM"
    )
    print("=" * 80)
    print(
        f"Linhas Auditadas:     {kpis['n_lines']} | "
        f"Produção: {kpis['annual_output_kt']:,.1f} kt/ano | "
        f"L2 APC: {kpis['l2_apc_lines']}/{kpis['n_lines']} "
        f"({kpis['l2_apc_coverage_pct']:.1f}%)"
    )
    print(
        f"Baseline Operacional: Rend. {kpis['mean_yield_pct']:.1f}% "
        f"({kpis['critical_yield_count']} crít.) | "
        f"Energia {kpis['mean_energy_gj']:.1f} GJ/t | "
        f"Carbono {kpis['mean_carbon_tco2']:.2f} tCO₂/t"
    )
    print(
        f"Perda Anual Evitável: R$ {kpis['total_annual_loss_brl'] / 1e6:,.1f}M"
    )
    print("-" * 80)
    print(
        f"Q1 Top 2 Polos:       {by_hub['share_pct'].iloc[:2].sum():.1f}% "
        f"(R$ {by_hub['perda_total_brl'].iloc[:2].sum() / 1e6:,.1f}M)"
    )
    print(
        f"Q1 Top 2 Produtos:    {by_prod['share_pct'].iloc[:2].sum():.1f}% "
        f"(R$ {by_prod['perda_total_brl'].iloc[:2].sum() / 1e6:,.1f}M)"
    )
    print(
        f"Q2 L2 APC vs Legado:  Rend. {q2['l2_yield_pct']:.1f}% vs "
        f"{q2['legacy_yield_pct']:.1f}% | "
        f"Energia {q2['l2_energy_gj']:.1f} vs {q2['legacy_energy_gj']:.1f} | "
        f"Perda {q2['legacy_loss_multiplier']:.1f}x maior no legado"
    )
    print("-" * 80)
    print(
        f"Q3 Aciaria 4.0 ({sim['impacted_lines']} linhas | "
        f"CAPEX R$ {sim['total_capex_brl'] / 1e6:.1f}M):"
    )
    print(
        f"   Rend. {sim['projected_yield_pct']:.1f}% | "
        f"Energia {sim['projected_energy_gj']:.1f} GJ/t | "
        f"Carbono {sim['projected_carbon_tco2']:.2f} tCO₂/t | "
        f"Críticos: {sim['projected_critical_yield_count']}"
    )
    print(
        f"   Economia R$ {sim['gross_savings_brl'] / 1e6:,.1f}M | "
        f"Líquido R$ {sim['net_year1_gain_brl'] / 1e6:,.1f}M | "
        f"ROI Líq. {sim['net_roi_multiple']:.2f}x | "
        f"Payback {sim['payback_months']:.1f}m"
    )
    print("-" * 80)
    print("Artefatos: " + " | ".join(path.name for path in artifacts))
    print("=" * 80)

    return {
        "kpis": kpis,
        "q1": q1,
        "q2": q2,
        "sim": sim,
        "artifacts": artifacts,
    }


if __name__ == "__main__":
    run_pipeline()
