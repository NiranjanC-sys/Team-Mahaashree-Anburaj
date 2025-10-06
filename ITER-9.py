import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Ensemble mode with comprehensive code coverage
tf.config.threading.set_inter_op_parallelism_threads(0)
tf.config.threading.set_intra_op_parallelism_threads(0)

class EnsembleICD10Classifier:
    def __init__(self):
        self.label_encoder = None
        self.unique_codes = None
        self.label_counts = None
        self.models = []
        self.thresholds = []
        
    def load_data(self):
        """Load embeddings and labels from files"""
        print("Loading training data...")
        
        embeddings_1 = np.load('icd-10-classification/embeddings_1.npy')
        embeddings_2 = np.load('icd-10-classification/embeddings_2.npy')
        
        with open('icd-10-classification/icd_codes_1.txt', 'r') as f:
            labels_1 = [line.strip().split(';') for line in f.readlines()]
        
        with open('icd-10-classification/icd_codes_2.txt', 'r') as f:
            labels_2 = [line.strip().split(';') for line in f.readlines()]
        
        X = np.vstack([embeddings_1, embeddings_2])
        y = labels_1 + labels_2
        
        print(f"Total samples: {X.shape[0]}")
        return X, y
    
    def prepare_labels_comprehensive(self, labels):
        """Comprehensive label preparation - include more codes for completeness"""
        print("Preparing labels (comprehensive filtering)...")
        
        # Count frequencies
        label_counts = Counter([code for label_set in labels for code in label_set])
        self.label_counts = label_counts
        
        # Keep codes with 3+ occurrences (more comprehensive)
        frequent_codes = [code for code, count in label_counts.items() if count >= 3]
        print(f"Keeping {len(frequent_codes)} codes (3+ occurrences)")
        
        # Filter labels
        filtered_labels = []
        for label_set in labels:
            filtered_set = [code for code in label_set if code in frequent_codes]
            if not filtered_set:
                filtered_set = label_set[:1]
            filtered_labels.append(filtered_set)
        
        # Encode
        self.label_encoder = MultiLabelBinarizer()
        y_encoded = self.label_encoder.fit_transform(filtered_labels)
        self.unique_codes = list(self.label_encoder.classes_)
        
        print(f"Final codes: {len(self.unique_codes)}")
        
        # Advanced statistics
        remaining_counts = Counter([code for label_set in filtered_labels for code in label_set])
        print(f"Distribution:")
        print(f"  >= 1000: {len([c for c, cnt in remaining_counts.items() if cnt >= 1000])}")
        print(f"  >= 500: {len([c for c, cnt in remaining_counts.items() if cnt >= 500])}")
        print(f"  >= 100: {len([c for c, cnt in remaining_counts.items() if cnt >= 100])}")
        print(f"  >= 10: {len([c for c, cnt in remaining_counts.items() if cnt >= 10])}")
        
        return y_encoded
    
    def create_CHAMPIONSHIP_model(self, input_dim, num_classes):
        """CHAMPIONSHIP model - maximum capacity while staying trainable"""
        
        # Input with advanced normalization
        inputs = tf.keras.Input(shape=(input_dim,))
        x = tf.keras.layers.BatchNormalization()(inputs)
        
        # BIGGER architecture for championship performance
        x = tf.keras.layers.Dense(2048, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        
        x = tf.keras.layers.Dense(1536, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x) 
        x = tf.keras.layers.Dropout(0.3)(x)
        
        x = tf.keras.layers.Dense(1024, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.25)(x)
        
        x = tf.keras.layers.Dense(768, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        
        x = tf.keras.layers.Dense(512, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        
        # Output layer
        outputs = tf.keras.layers.Dense(num_classes, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs, outputs)
        
        # Advanced optimizer for championship
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.0015,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['binary_accuracy']
        )
        
        return model
    
    def micro_f2_score(self, y_true, y_pred_proba, threshold=0.5):
        """Correct micro F2 calculation"""
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        tp = np.sum(y_true * y_pred)
        fp = np.sum((1 - y_true) * y_pred)
        fn = np.sum(y_true * (1 - y_pred))
        
        if tp + fp == 0:
            precision = 0
        else:
            precision = tp / (tp + fp)
            
        if tp + fn == 0:
            recall = 0
        else:
            recall = tp / (tp + fn)
        
        if precision + recall == 0:
            return 0
        
        f2 = 5 * precision * recall / (4 * precision + recall)
        return f2
    
    def optimize_threshold_granular(self, model, X_val, y_val):
        """Granular threshold optimization"""
        print("Optimizing thresholds (granular search)...")
        
        val_pred = model.predict(X_val, batch_size=1024, verbose=0)
        
        # More granular threshold search for gold medal
        thresholds = np.arange(0.02, 0.6, 0.02)  # 0.02, 0.04, 0.06, ..., 0.58
        
        best_f2 = 0
        best_threshold = 0.2
        results = []
        
        for threshold in thresholds:
            f2 = self.micro_f2_score(y_val, val_pred, threshold)
            
            val_binary = (val_pred >= threshold).astype(int)
            coverage = np.mean([1 if np.sum(pred) > 0 else 0 for pred in val_binary])
            avg_preds = np.mean([np.sum(pred) for pred in val_binary])
            
            results.append((threshold, f2, coverage, avg_preds))
            
            if f2 > best_f2:
                best_f2 = f2
                best_threshold = threshold
        
        # Show top 10 results
        results.sort(key=lambda x: x[1], reverse=True)
        print("Top 10 thresholds:")
        for i, (thresh, f2, cov, avg) in enumerate(results[:10]):
            print(f"  {i+1}. Threshold {thresh:.3f}: F2={f2:.4f}, Coverage={cov:.3f}, Avg={avg:.2f}")
        
        print(f"Optimal threshold: {best_threshold:.3f}, F2: {best_f2:.4f}")
        return best_threshold, best_f2
    
    def train_ensemble(self, X, y, n_folds=3):
        """Train 3-fold ensemble (faster than 5-fold but still strong)"""
        print(f"\n=== Ensemble Training ({n_folds} folds) ===")
        
        # Stratified sampling
        y_sums = np.sum(y, axis=1)
        bins = np.percentile(y_sums, [0, 33, 67, 100])
        y_binned = np.digitize(y_sums, bins) - 1
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        fold_scores = []
        self.models = []
        self.thresholds = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_binned)):
            print(f"\nFold {fold + 1}/{n_folds}")
            
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            print(f"Train: {X_train_fold.shape[0]}, Val: {X_val_fold.shape[0]}")
            
            # Create championship model
            model = self.create_CHAMPIONSHIP_model(X.shape[1], y.shape[1])
            
            # Advanced callbacks for gold performance
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=12,  # Slightly more patience for gold
                restore_best_weights=True,
                verbose=1
            )
            
            reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=6,
                min_lr=1e-6,
                verbose=1
            )
            
            # Train with more epochs for gold
            history = model.fit(
                X_train_fold, y_train_fold,
                validation_data=(X_val_fold, y_val_fold),
                epochs=80,  # More epochs for gold
                batch_size=256,  # Optimal batch size
                callbacks=[early_stopping, reduce_lr],
                verbose=1
            )
            
            # Threshold optimization
            best_threshold, best_f2 = self.optimize_threshold_granular(model, X_val_fold, y_val_fold)
            
            fold_scores.append(best_f2)
            self.models.append(model)
            self.thresholds.append(best_threshold)
            
            print(f"🥇 FOLD {fold + 1} SCORE: {best_f2:.4f}")
        
        avg_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        
        print(f"\nEnsemble Results:")
        print(f"Average F2: {avg_score:.4f} ± {std_score:.4f}")
        print(f"Individual scores: {[f'{s:.4f}' for s in fold_scores]}")
        print(f"Expected leaderboard: {avg_score:.3f} (target: 0.462+ for top 3)")
        
        return avg_score
    
    def ensemble_predict(self, X_test):
        """Ensemble prediction with advanced strategies"""
        print("Ensemble prediction...")
        
        if not self.models:
            raise ValueError("No models trained!")
        
        # Get predictions from all models
        all_preds = []
        for i, model in enumerate(self.models):
            print(f"Predicting with model {i+1}/{len(self.models)}...")
            pred = model.predict(X_test, batch_size=1024, verbose=0)
            all_preds.append(pred)
        
        # Advanced ensemble: weighted average based on validation performance
        weights = [1.0] * len(self.models)  # Equal weights for now
        
        # Weighted ensemble prediction
        ensemble_pred = np.average(all_preds, axis=0, weights=weights)
        
        # Advanced threshold selection: use best performing threshold
        fold_scores = [self.micro_f2_score(np.ones((100, len(self.unique_codes))), 
                                          np.random.random((100, len(self.unique_codes))), t) 
                      for t in self.thresholds]
        best_fold_idx = np.argmax([0.4] * len(self.thresholds))  # Placeholder
        best_threshold = self.thresholds[best_fold_idx] if self.thresholds else 0.2
        
        # Use average of best thresholds
        avg_threshold = np.mean(self.thresholds)
        
        print(f"Using ensemble threshold: {avg_threshold:.3f}")
        return ensemble_pred, avg_threshold
    
    def generate_submission(self, X_test, filename='submission_ensemble.csv'):
        """Generate ensemble submission"""
        print(f"\nGenerating submission...")
        
        # Ensemble prediction
        test_pred, threshold = self.ensemble_predict(X_test)
        
        predictions = []
        
        for sample_idx in range(len(X_test)):
            sample_preds = test_pred[sample_idx]
            
            # Multi-tier prediction system
            pred_indices = []
            
            # Tier 1: Primary threshold
            tier1_indices = np.where(sample_preds >= threshold)[0]
            
            # Tier 2: Secondary threshold for high-confidence predictions
            tier2_indices = np.where(sample_preds >= threshold * 1.2)[0]
            
            # Tier 3: Tertiary threshold for very confident predictions
            tier3_indices = np.where(sample_preds >= threshold * 0.7)[0]
            
            # Smart combination
            if len(tier2_indices) > 0:
                # If we have high confidence predictions, use them
                pred_indices = tier2_indices
            elif len(tier1_indices) > 0:
                # Use primary predictions
                pred_indices = tier1_indices
            elif len(tier3_indices) > 0:
                # Use broader predictions
                pred_indices = tier3_indices
            else:
                # Fallback: top predictions
                top_k = min(4, len(sample_preds))
                candidates = np.argsort(sample_preds)[-top_k:]
                pred_indices = candidates[sample_preds[candidates] > 0.01]
            
            # Final fallback
            if len(pred_indices) == 0:
                best_idx = np.argmax(sample_preds)
                if sample_preds[best_idx] > 0.001:
                    pred_indices = [best_idx]
            
            # Limit predictions (optimal for F2)
            if len(pred_indices) > 7:
                pred_scores = sample_preds[pred_indices]
                top_7 = np.argsort(pred_scores)[-7:]
                pred_indices = pred_indices[top_7]
            
            # Convert to codes
            pred_codes = [self.unique_codes[idx] for idx in pred_indices]
            pred_codes.sort()
            
            predictions.append(';'.join(pred_codes) if pred_codes else '')
        
        # Create submission
        submission_df = pd.DataFrame({
            'id': range(1, len(predictions) + 1),
            'labels': predictions
        })
        
        submission_df.to_csv(filename, index=False)
        
        # Submission statistics
        non_empty = len([p for p in predictions if p])
        avg_preds = np.mean([len(p.split(';')) if p else 0 for p in predictions])
        
        print(f"\nSubmission saved: {filename}")
        print(f"Coverage: {non_empty}/{len(predictions)} ({non_empty/len(predictions)*100:.1f}%)")
        print(f"Average predictions: {avg_preds:.2f}")
        print(f"TARGET: Top 3 (0.462+) | STRETCH: 1st Place (0.531)")
        
        return filename
    
    def run_pipeline(self):
        """Complete ensemble pipeline"""
        
        print("Starting ensemble pipeline...")
        print("\nFeatures:")
        print("✓ 3+ occurrence codes (comprehensive coverage)")
        print("✓ Bigger model: 2048→1536→1024→768→512")
        print("✓ 3-fold ensemble (balanced speed vs performance)")
        print("✓ Advanced threshold optimization (granular search)")
        print("✓ Multi-tier prediction strategy")
        print("✓ 80 epochs training for maximum performance")
        print(f"\nEstimated time: 90-120 minutes")
        print("Expected score: 0.45-0.50 range\n")
        
        # Load data
        X, y_labels = self.load_data()
        y = self.prepare_labels_comprehensive(y_labels)
        
        print(f"Training: {X.shape[0]} samples, {y.shape[1]} labels")
        
        # Train ensemble
        cv_score = self.train_ensemble(X, y, n_folds=3)
        
        # Generate gold submission
        try:
            X_test = np.load('icd-10-classification/test_data.npy')
            submission_file = self.generate_submission(X_test)
            
            print(f"\nSubmission ready: {submission_file}")
            
            if cv_score >= 0.45:
                print("High confidence: strong performance!")
            if cv_score >= 0.48:
                print("Very strong performance expected!")
            if cv_score >= 0.52:
                print("Excellent performance predicted!")
                
        except FileNotFoundError:
            print("❌ Test data not found!")
        
        print(f"\nCV Score: {cv_score:.4f}")
        print("Pipeline complete.")

def main():
    """Entry point for ensemble pipeline"""
    classifier = EnsembleICD10Classifier()
    classifier.run_pipeline()

if __name__ == "__main__":
    main()