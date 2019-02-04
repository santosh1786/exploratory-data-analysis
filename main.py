"""Main analysis script for retail sales dataset."""

from src.data_loader import load_data, get_summary_stats, clean_data
from src.visualizations import plot_distribution, plot_correlation_matrix


def run_analysis(filepath: str):
    """Run the complete EDA pipeline."""
    print(f"Loading data from {filepath}...")
    df = load_data(filepath)

    print("\nDataset Summary:")
    stats = get_summary_stats(df)
    print(f"  Shape: {stats['shape']}")
    print(f"  Missing values: {sum(stats['missing'].values())}")

    df = clean_data(df)
    print("\nData cleaned successfully.")

    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols[:3]:
        plot_distribution(df, col, save_path=f"output/{col}_dist.png")

    plot_correlation_matrix(df, save_path="output/correlation_matrix.png")
    print("\nVisualizations saved to output/ directory.")
    return df


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/dataset.csv"
    run_analysis(path)
