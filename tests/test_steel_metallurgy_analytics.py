"""Testes unitários e de integridade analítica do SteelCast Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline_steel_metallurgy_analytics import (
    DATASET_PATH,
    REQUIRED_COLUMNS,
    AciariaPlanConfig,
    build_steel_dataset,
    classify_carbon_intensity_tiers,
    classify_energy_intensity_tiers,
    classify_metallic_yield_tiers,
    compute_executive_kpis,
    export_visual_reports,
    load_or_generate_dataset,
    parse_bool_flag,
    responder_pergunta_1,
    responder_pergunta_2,
    simulate_aciaria_4_0,
)


@pytest.fixture(scope="module")
def calibrated_df() -> pd.DataFrame:
    """Carrega uma única vez a base calibrada de 500 linhas."""
    return load_or_generate_dataset(DATASET_PATH)


def test_load_calibrated_csv_schema_and_integrity(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida contagem, 17 colunas canônicas, nulos e chave única."""
    assert len(calibrated_df) == 500
    assert tuple(calibrated_df.columns) == REQUIRED_COLUMNS
    assert int(calibrated_df.isna().sum().sum()) == 0
    assert calibrated_df["line_id"].nunique() == 500


def test_parse_bool_flag_handles_bool_int_and_sim_nao() -> None:
    """Valida conversão segura de bool, 0/1, Sim/Não e erro em inválido."""
    assert parse_bool_flag(pd.Series([True, False])).tolist() == [True, False]
    assert parse_bool_flag(pd.Series([1, 0, 1])).tolist() == [
        True,
        False,
        True,
    ]
    assert parse_bool_flag(pd.Series(["Sim", "Nao", "Não"])).tolist() == [
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="inválidos"):
        parse_bool_flag(pd.Series(["talvez"]))


def test_mathematical_loss_identity(calibrated_df: pd.DataFrame) -> None:
    """Garante identidade exata entre perda total e soma dos 3 vetores."""
    components = (
        calibrated_df["yield_loss_brl"]
        + calibrated_df["energy_loss_brl"]
        + calibrated_df["carbon_quality_loss_brl"]
    )
    assert float(
        (calibrated_df["total_annual_loss_brl"] - components).abs().max()
    ) == 0.0


def test_tier_classifications_match_csv(calibrated_df: pd.DataFrame) -> None:
    """Valida 100% de aderência dos classificadores vetorizados ao CSV."""
    y_ok = (
        calibrated_df["yield_status"].to_numpy()
        == classify_metallic_yield_tiers(calibrated_df["metallic_yield_pct"])
    )
    e_ok = (
        calibrated_df["energy_status"].to_numpy()
        == classify_energy_intensity_tiers(
            calibrated_df["energy_intensity_gj_t"]
        )
    )
    c_ok = (
        calibrated_df["carbon_status"].to_numpy()
        == classify_carbon_intensity_tiers(
            calibrated_df["carbon_intensity_tco2_t"]
        )
    )
    assert bool(y_ok.all())
    assert bool(e_ok.all())
    assert bool(c_ok.all())


def test_executive_kpis_baseline_accuracy(calibrated_df: pd.DataFrame) -> None:
    """Confirma KPIs executivos do baseline auditado."""
    kpis = compute_executive_kpis(calibrated_df)
    assert kpis["annual_output_kt"] == pytest.approx(100574.5, abs=1.0)
    assert kpis["total_annual_loss_brl"] / 1e6 == pytest.approx(2382.4, abs=0.2)
    assert kpis["mean_yield_pct"] == pytest.approx(89.4, abs=0.1)
    assert kpis["critical_yield_count"] == 276
    assert kpis["mean_energy_gj"] == pytest.approx(20.7, abs=0.1)
    assert kpis["critical_energy_count"] == 233
    assert kpis["mean_carbon_tco2"] == pytest.approx(1.73, abs=0.01)
    assert kpis["critical_carbon_count"] == 249
    assert kpis["l2_apc_coverage_pct"] == pytest.approx(40.4, abs=0.1)


def test_q1_pareto_concentration_hub_and_product(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida concentração Pareto nos Top 2 polos e Top 2 produtos."""
    q1 = responder_pergunta_1(calibrated_df)
    by_hub = q1["by_hub"]
    by_prod = q1["by_product"]

    assert by_hub["share_pct"].iloc[:2].sum() == pytest.approx(70.5, abs=0.2)
    assert "Vale do Aço" in str(by_hub["hub"].iloc[0])
    assert "Vale do Paraíba" in str(by_hub["hub"].iloc[1])

    assert by_prod["share_pct"].iloc[:2].sum() == pytest.approx(71.4, abs=0.2)
    assert "Hot-Rolled Coil" in str(by_prod["product_line"].iloc[0])
    assert "Slabs Exportação" in str(by_prod["product_line"].iloc[1])


def test_q2_causal_l2_apc_vs_legacy_impact(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida efeito causal L2 APC + Digital Twin vs. Legado."""
    q2 = responder_pergunta_2(calibrated_df)
    assert q2["l2_yield_pct"] == pytest.approx(95.0, abs=0.1)
    assert q2["legacy_yield_pct"] == pytest.approx(85.6, abs=0.1)
    assert q2["l2_energy_gj"] == pytest.approx(16.9, abs=0.1)
    assert q2["legacy_energy_gj"] == pytest.approx(23.2, abs=0.1)
    assert q2["l2_carbon_tco2"] == pytest.approx(1.27, abs=0.01)
    assert q2["legacy_carbon_tco2"] == pytest.approx(2.05, abs=0.01)
    assert q2["legacy_loss_multiplier"] == pytest.approx(13.7, abs=0.1)


def test_q3_vectorized_aciaria_4_0_targets_and_roi(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida metas Worldsteel/ISO/CBAM e retorno do Plano Aciaria 4.0."""
    sim = simulate_aciaria_4_0(calibrated_df, AciariaPlanConfig())
    assert sim["impacted_lines"] == 298
    assert sim["total_capex_brl"] == 160_000_000
    assert sim["projected_yield_pct"] >= 92.0
    assert sim["projected_energy_gj"] <= 18.5
    assert sim["projected_carbon_tco2"] <= 1.45
    assert sim["projected_critical_yield_count"] == 0
    assert sim["gross_savings_brl"] / 1e6 == pytest.approx(1783.6, abs=1.0)
    assert sim["net_roi_multiple"] == pytest.approx(10.15, abs=0.05)
    assert sim["payback_months"] == pytest.approx(1.1, abs=0.1)


def test_vectorized_generator_and_bool_flag_parity(
    calibrated_df: pd.DataFrame,
) -> None:
    """Verifica determinismo do gerador e paridade bool, Sim/Nao e int64."""
    df_a = build_steel_dataset(seed=7)
    df_b = build_steel_dataset(seed=7)
    assert len(df_a) == 500
    assert tuple(df_a.columns) == REQUIRED_COLUMNS
    assert int(df_a.isna().sum().sum()) == 0
    pd.testing.assert_frame_equal(df_a, df_b)

    l2_bool = parse_bool_flag(calibrated_df["has_l2_apc_twin"])
    df_str = calibrated_df.copy()
    df_int = calibrated_df.copy()
    df_str["has_l2_apc_twin"] = np.where(l2_bool, "Sim", "Nao")
    df_int["has_l2_apc_twin"] = l2_bool.astype(np.int64)
    cfg = AciariaPlanConfig()
    res_bool = simulate_aciaria_4_0(calibrated_df, cfg)
    assert res_bool == simulate_aciaria_4_0(df_str, cfg)
    assert res_bool == simulate_aciaria_4_0(df_int, cfg)


def test_export_visual_reports_creates_png_and_cdn_html(
    calibrated_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Confirma geração do PNG 300 DPI e HTML Plotly CDN em tmp_path."""
    png_path, html_path = export_visual_reports(
        calibrated_df, out_dir=tmp_path
    )
    assert png_path.exists() and png_path.stat().st_size > 1_000
    assert html_path.exists() and html_path.stat().st_size > 1_000
    assert html_path.stat().st_size < 300_000
    assert "cdn.plot.ly" in html_path.read_text(encoding="utf-8")
