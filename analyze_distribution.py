import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.decomposition import PCA
from sklearn.preprocessing import MultiLabelBinarizer
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('default')

def load_data():
    """Load and combine data"""
    print("Loading data...")
    
    # Load embeddings
    embeddings_1 = np.load('icd-10-classification/embeddings_1.npy')
    embeddings_2 = np.load('icd-10-classification/embeddings_2.npy')
    
    # Load labels
    with open('icd-10-classification/icd_codes_1.txt', 'r') as f:
        labels_1 = [line.strip().split(';') for line in f.readlines()]
    with open('icd-10-classification/icd_codes_2.txt', 'r') as f:
        labels_2 = [line.strip().split(';') for line in f.readlines()]
    
    # Combine data
    X = np.vstack([embeddings_1, embeddings_2])
    y = labels_1 + labels_2
    
    print(f"Total samples: {len(y)}")
    print(f"Embedding dimension: {X.shape[1]}")
    return X, y

def analyze_label_distribution(y):
    """Analyze and visualize label distribution"""
    print("\n=== Label Distribution Analysis ===")
    
    # Count code frequencies
    label_counts = Counter([code for label_set in y for code in label_set])
    
    # Plot code frequency distribution
    plt.figure(figsize=(15, 6))
    frequencies = sorted(label_counts.values(), reverse=True)
    plt.plot(frequencies, linewidth=2)
    plt.yscale('log')
    plt.title('ICD-10 Code Frequency Distribution (Log Scale)', fontsize=14)
    plt.xlabel('Code Rank', fontsize=12)
    plt.ylabel('Frequency (log)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('code_frequency_distribution.png')
    plt.close()
    
    # Plot labels per sample distribution
    labels_per_sample = [len(label_set) for label_set in y]
    plt.figure(figsize=(12, 6))
    plt.hist(labels_per_sample, bins=range(max(labels_per_sample)+2), 
            align='left', rwidth=0.8)
    plt.title('Distribution of Labels per Sample', fontsize=14)
    plt.xlabel('Number of Labels', fontsize=12)
    plt.ylabel('Count of Samples', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('labels_per_sample_distribution.png')
    plt.close()
    
    # Print statistics
    print("\nLabel Statistics:")
    print(f"Total unique codes: {len(label_counts)}")
    print(f"Average labels per sample: {np.mean(labels_per_sample):.2f}")
    print(f"Median labels per sample: {np.median(labels_per_sample):.2f}")
    print(f"Max labels per sample: {max(labels_per_sample)}")
    
    return label_counts

def analyze_code_tiers(label_counts):
    """Analyze code frequency tiers"""
    print("\n=== Code Frequency Tier Analysis ===")
    
    # Define tiers
    tiers = {
        'Very Frequent (1000+)': len([c for c in label_counts.values() if c >= 1000]),
        'Frequent (100-999)': len([c for c in label_counts.values() if 100 <= c < 1000]),
        'Medium (20-99)': len([c for c in label_counts.values() if 20 <= c < 100]),
        'Rare (5-19)': len([c for c in label_counts.values() if 5 <= c < 20]),
        'Very Rare (<5)': len([c for c in label_counts.values() if c < 5])
    }
    
    # Calculate coverage
    total_occurrences = sum(label_counts.values())
    coverage = {
        'Very Frequent (1000+)': sum(c for c in label_counts.values() if c >= 1000),
        'Frequent (100-999)': sum(c for c in label_counts.values() if 100 <= c < 1000),
        'Medium (20-99)': sum(c for c in label_counts.values() if 20 <= c < 100),
        'Rare (5-19)': sum(c for c in label_counts.values() if 5 <= c < 20),
        'Very Rare (<5)': sum(c for c in label_counts.values() if c < 5)
    }
    
    # Plot tier distribution
    plt.figure(figsize=(15, 7))
    plt.subplot(1, 2, 1)
    plt.bar(range(len(tiers)), tiers.values())
    plt.xticks(range(len(tiers)), tiers.keys(), rotation=45, ha='right')
    plt.title('Number of Codes per Tier', fontsize=14)
    plt.ylabel('Number of Codes', fontsize=12)
    
    # Plot coverage
    plt.subplot(1, 2, 2)
    coverage_pct = {k: v/total_occurrences*100 for k, v in coverage.items()}
    plt.bar(range(len(coverage_pct)), coverage_pct.values())
    plt.xticks(range(len(coverage_pct)), coverage_pct.keys(), rotation=45, ha='right')
    plt.title('Coverage by Tier', fontsize=14)
    plt.ylabel('% of Total Occurrences', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('code_tiers_analysis.png')
    plt.close()
    
    # Print statistics
    print("\nTier Statistics:")
    for tier in tiers:
        print(f"{tier}: {tiers[tier]} codes ({coverage_pct[tier]:.1f}% coverage)")

def analyze_embeddings(X):
    """Analyze embedding characteristics"""
    print("\n=== Embedding Analysis ===")
    
    # Calculate norms
    norms = np.linalg.norm(X, axis=1)
    
    # Plot norm distribution
    plt.figure(figsize=(12, 6))
    plt.hist(norms, bins=50, density=True)
    plt.title('Distribution of Embedding L2 Norms', fontsize=14)
    plt.xlabel('L2 Norm', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('embedding_norms_distribution.png')
    plt.close()
    
    # PCA analysis
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Plot PCA
    plt.figure(figsize=(12, 12))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, s=1)
    plt.title('PCA of Embeddings (First Two Components)', fontsize=14)
    plt.xlabel('First Principal Component', fontsize=12)
    plt.ylabel('Second Principal Component', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('embedding_pca.png')
    plt.close()
    
    # Print statistics
    print("\nEmbedding Statistics:")
    print(f"Mean L2 norm: {np.mean(norms):.3f}")
    print(f"Std L2 norm: {np.std(norms):.3f}")
    print(f"Explained variance ratio (2 components): {pca.explained_variance_ratio_.sum():.3f}")

def analyze_cumulative_coverage(label_counts):
    """Analyze cumulative coverage of codes"""
    print("\n=== Cumulative Coverage Analysis ===")
    
    # Sort codes by frequency
    sorted_counts = sorted(label_counts.values(), reverse=True)
    cumsum = np.cumsum(sorted_counts)
    total = cumsum[-1]
    
    # Plot cumulative coverage
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, len(cumsum) + 1), cumsum/total * 100, linewidth=2)
    plt.title('Cumulative Coverage by Number of Codes', fontsize=14)
    plt.xlabel('Number of Most Frequent Codes', fontsize=12)
    plt.ylabel('% of Total Occurrences', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add reference lines
    plt.axhline(y=80, color='r', linestyle='--', alpha=0.5)
    plt.axhline(y=90, color='r', linestyle='--', alpha=0.5)
    plt.text(len(cumsum)*0.02, 81, '80% coverage', color='r')
    plt.text(len(cumsum)*0.02, 91, '90% coverage', color='r')
    
    plt.savefig('cumulative_coverage.png')
    plt.close()
    
    # Print statistics
    codes_for_80 = np.where(cumsum/total >= 0.8)[0][0] + 1
    codes_for_90 = np.where(cumsum/total >= 0.9)[0][0] + 1
    print(f"\nCoverage Statistics:")
    print(f"Number of codes needed for 80% coverage: {codes_for_80}")
    print(f"Number of codes needed for 90% coverage: {codes_for_90}")

def main():
    # Load data
    X, y = load_data()
    
    # Run analyses
    label_counts = analyze_label_distribution(y)
    analyze_code_tiers(label_counts)
    analyze_embeddings(X)
    analyze_cumulative_coverage(label_counts)
    
    print("\n=== Analysis Complete ===")
    print("Generated visualization files:")
    print("1. code_frequency_distribution.png")
    print("2. labels_per_sample_distribution.png")
    print("3. code_tiers_analysis.png")
    print("4. embedding_norms_distribution.png")
    print("5. embedding_pca.png")
    print("6. cumulative_coverage.png")

if __name__ == "__main__":
    main()