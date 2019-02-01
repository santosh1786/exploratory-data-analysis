"""Visualization functions for retail sales data."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_distribution(df: pd.DataFrame, column: str, save_path: str = None):
    """Plot distribution of a numeric column."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(df[column], bins=30, edgecolor="black", alpha=0.7)
    axes[0].set_title(f"Distribution of {column}")
    axes[0].set_xlabel(column)
    axes[0].set_ylabel("Frequency")
    sns.boxplot(data=df, y=column, ax=axes[1])
    axes[1].set_title(f"Box Plot of {column}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None):
    """Plot correlation heatmap for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    corr_matrix = numeric_df.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_top_categories(df: pd.DataFrame, column: str, top_n: int = 10):
    """Plot top N categories by frequency."""
    top = df[column].value_counts().head(top_n)
    plt.figure(figsize=(10, 6))
    top.plot(kind="barh", color="steelblue")
    plt.title(f"Top {top_n} {column}")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.close()
