import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1) ler o csv (deixa o arquivo na mesma pasta)
df = pd.read_csv("medical_examination.csv")

# 2) coluna overweight pelo IMC (peso / altura^2). >25 = 1, senão 0
df["overweight"] = ((df["weight"] / ((df["height"] / 100) ** 2)) > 25).astype(int)

# 3) normalizar: 0 = bom, 1 = ruim
df["cholesterol"] = (df["cholesterol"] > 1).astype(int)
df["gluc"] = (df["gluc"] > 1).astype(int)

def draw_cat_plot():
    # 5) deixar no formato longo
    df_cat = pd.melt(
        df,
        id_vars=["cardio"],
        value_vars=["active", "alco", "cholesterol", "gluc", "overweight", "smoke"],
    )

    # 6) contar valores
    df_cat = (
        df_cat.groupby(["cardio", "variable", "value"])
        .size()
        .reset_index(name="total")
    )

    # 7) gráfico de barras
    g = sns.catplot(
        data=df_cat,
        x="variable", y="total",
        hue="value", col="cardio",
        kind="bar"
    )

    # 8) figura final
    fig = g.fig

    # 9) salvar (os testes pedem isso)
    fig.savefig("catplot.png")
    return fig

def draw_heat_map():
    # 11) limpar dados “tortos”/extremos
    df_heat = df[
        (df["ap_lo"] <= df["ap_hi"]) &
        (df["height"] >= df["height"].quantile(0.025)) &
        (df["height"] <= df["height"].quantile(0.975)) &
        (df["weight"] >= df["weight"].quantile(0.025)) &
        (df["weight"] <= df["weight"].quantile(0.975))
    ]

    # 12) correlação
    corr = df_heat.corr(numeric_only=True)

    # 13) máscara pro triângulo de cima
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14) figura
    fig, ax = plt.subplots(figsize=(12, 12))

    # 15) heatmap
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.5}
    )

    # 16) salvar (os testes também checam isso)
    fig.savefig("heatmap.png")
    return fig
