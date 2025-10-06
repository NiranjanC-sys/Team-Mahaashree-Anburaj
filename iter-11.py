import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class DualModelEnsembleClassifier:
    def __init__(self):
        self.label_encoder = None
        self.unique_codes = None
        self.models = []
        
    def load_data(self):
        """Load embeddings and labels"""
        print("Loading data...")
        
        embeddings_1 = np.load('icd-10-classification/embeddings_1.npy')
        embeddings_2 = np.load('icd-10-classification/embeddings_2.npy')
        
        with open('icd-10-classification/icd_codes_1.txt', 'r') as f:
            labels_1 = [line.strip().split(';') for line in f.readlines()]
        
        with open('icd-10-classification/icd_codes_2.txt', 'r') as f:
            labels_2 = [line.strip().split(';') for line in f.readlines()]
        
        X = np.vstack([embeddings_1, embeddings_2])
        y = labels_1 + labels_2
        
        return X, y
    
    def prepare_labels_frequent(self, labels):
        """Focus on frequent codes to stabilize training and evaluation"""
        print("Preparing labels (frequent-code filtering)...")
        
        label_counts = Counter([code for label_set in labels for code in label_set])
        
        # Keep codes that appear at least 100 times (stability threshold)
        frequent_codes = [code for code, count in label_counts.items() if count >= 100]
        print(f"Keeping {len(frequent_codes)} frequent codes (>=100 occurrences)")
        
        # Filter to most predictable
        filtered_labels = []
        for label_set in labels:
            filtered_set = [code for code in label_set if code in frequent_codes]
            if not filtered_set:
                # If no predictable codes, take the most frequent from original
                most_frequent = max(label_set, key=lambda x: label_counts.get(x, 0))
                if label_counts.get(most_frequent, 0) >= 50:
                    filtered_set = [most_frequent]
                else:
                    filtered_set = label_set[:1]
            filtered_labels.append(filtered_set)
        
        self.label_encoder = MultiLabelBinarizer()
        y_encoded = self.label_encoder.fit_transform(filtered_labels)
        self.unique_codes = list(self.label_encoder.classes_)
        
        print(f"Final label space after filtering: {len(self.unique_codes)} codes")
        return y_encoded
    
    def create_dl_model(self, input_dim, num_classes):
        """Feedforward network for multilabel classification"""
        
        model = tf.keras.Sequential([
            # Fast but effective architecture
            tf.keras.layers.Dense(1024, activation='relu', input_shape=(input_dim,)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            
            tf.keras.layers.Dense(num_classes, activation='sigmoid')
        ])
        
        # Optimizer
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.002)
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['binary_accuracy']
        )
        
        return model
    
    def create_rf_model(self, num_classes):
        """RandomForest wrapped as MultiOutput for multilabel tasks"""
        
        # Fast Random Forest with good parameters
        rf = RandomForestClassifier(
            n_estimators=50,  # Fast but effective
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            n_jobs=-1,  # Use all cores
            random_state=42,
            class_weight='balanced'
        )
        
        return MultiOutputClassifier(rf, n_jobs=-1)
    
    def micro_f2_score(self, y_true, y_pred_proba, threshold=0.5):
        """Compute micro-averaged F2 score given probabilities and a threshold"""
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        tp = np.sum(y_true * y_pred)
        fp = np.sum((1 - y_true) * y_pred)
        fn = np.sum(y_true * (1 - y_pred))
        
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        
        if precision + recall == 0:
            return 0
        
        f2 = 5 * precision * recall / (4 * precision + recall)
        return f2
    
    def train_dual_models(self, X, y):
        """Train neural network and random forest, then tune thresholds"""
        
        print("\nTraining dual models (Neural Net + Random Forest)...")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        
        print(f"Split sizes -> train: {X_train.shape[0]}, val: {X_val.shape[0]}")
        
        # Model 1: Neural network
        print("\nTraining model 1: Neural network")
        dl_model = self.create_dl_model(X.shape[1], y.shape[1])
        
        # Fast training
        early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
        
        dl_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=40,
            batch_size=512,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        # Model 2: Random forest
        print("\nTraining model 2: Random forest")
        rf_model = self.create_rf_model(y.shape[1])
        
        # Train RF (faster on smaller dataset)
        print("Training Random Forest...")
        rf_model.fit(X_train, y_train)
        
        # Threshold optimization for both models
        print("\nOptimizing thresholds (per-model and ensemble)...")
        
        # DL predictions
        dl_pred = dl_model.predict(X_val, verbose=0)
        
        # RF predictions  
        rf_pred_proba = rf_model.predict_proba(X_val)
        rf_pred = np.zeros((X_val.shape[0], y.shape[1]))
        
        for i in range(y.shape[1]):
            if len(rf_pred_proba[i].shape) > 1 and rf_pred_proba[i].shape[1] > 1:
                rf_pred[:, i] = rf_pred_proba[i][:, 1]
            else:
                rf_pred[:, i] = rf_pred_proba[i][:, 0]
        
        # Find best thresholds
        best_dl_thresh = self.optimize_threshold_fast(y_val, dl_pred, "Deep Learning")
        best_rf_thresh = self.optimize_threshold_fast(y_val, rf_pred, "Random Forest")
        
        # Ensemble evaluation
        ensemble_pred = 0.6 * dl_pred + 0.4 * rf_pred  # Weight towards NN
        best_ensemble_thresh = self.optimize_threshold_fast(y_val, ensemble_pred, "ENSEMBLE")
        
        print("Models trained and thresholds selected.")
        
        return (dl_model, best_dl_thresh), (rf_model, best_rf_thresh), best_ensemble_thresh
    
    def optimize_threshold_fast(self, y_true, y_pred, model_name):
        """Fast threshold optimization"""
        
        best_f2 = 0
        best_threshold = 0.3
        
        for threshold in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
            f2 = self.micro_f2_score(y_true, y_pred, threshold)
            
            if f2 > best_f2:
                best_f2 = f2
                best_threshold = threshold
        
        print(f"{model_name}: best threshold={best_threshold:.2f}, F2={best_f2:.4f}")
        return best_threshold
    
    def generate_submission(self, models_info, ensemble_threshold, X_test, filename='submission_dual_ensemble.csv'):
        """Generate submission with dual-model ensemble"""
        
        print(f"\nGenerating submission (dual-model ensemble)...")
        
        dl_model, dl_thresh = models_info[0]
        rf_model, rf_thresh = models_info[1]
        
        # Get predictions from both models
        print("Neural network predictions...")
        dl_pred = dl_model.predict(X_test, batch_size=1024, verbose=1)
        
        print("Random forest predictions...")
        rf_pred_proba = rf_model.predict_proba(X_test)
        rf_pred = np.zeros((X_test.shape[0], len(self.unique_codes)))
        
        for i in range(len(self.unique_codes)):
            if len(rf_pred_proba[i].shape) > 1 and rf_pred_proba[i].shape[1] > 1:
                rf_pred[:, i] = rf_pred_proba[i][:, 1]
            else:
                rf_pred[:, i] = rf_pred_proba[i][:, 0]
        
        # Weighted combination
        ensemble_pred = 0.6 * dl_pred + 0.4 * rf_pred
        
        predictions = []
        
        for sample_idx in range(len(X_test)):
            sample_preds = ensemble_pred[sample_idx]
            
            # Multi-threshold strategy
            pred_indices = []
            
            # Primary: Ensemble threshold
            primary_indices = np.where(sample_preds >= ensemble_threshold)[0]
            
            if len(primary_indices) > 0:
                pred_indices = primary_indices
            else:
                # Fallback 1: Individual model thresholds
                dl_indices = np.where(dl_pred[sample_idx] >= dl_thresh * 0.8)[0]
                rf_indices = np.where(rf_pred[sample_idx] >= rf_thresh * 0.8)[0]
                
                # Combine unique predictions
                pred_indices = list(set(dl_indices.tolist() + rf_indices.tolist()))
            
            # Final fallback: Top predictions
            if len(pred_indices) == 0:
                top_3 = np.argsort(sample_preds)[-3:]
                pred_indices = top_3[sample_preds[top_3] > 0.05].tolist()
            
            # Safety net
            if len(pred_indices) == 0:
                best_idx = np.argmax(sample_preds)
                if sample_preds[best_idx] > 0.01:
                    pred_indices = [best_idx]
            
            # Optimal limiting for F2
            if len(pred_indices) > 4:
                pred_scores = sample_preds[pred_indices]
                top_4 = np.argsort(pred_scores)[-4:]
                pred_indices = [pred_indices[i] for i in top_4]
            
            # Convert to codes
            pred_codes = [self.unique_codes[idx] for idx in pred_indices]
            pred_codes.sort()
            
            predictions.append(';'.join(pred_codes) if pred_codes else '')
        
        # Save submission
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
        print(f"Note: tune thresholds/weights to target higher F2.")
        
        return filename
    
    def run_pipeline(self):
        """Run training and submission generation pipeline"""
        
        print("Starting pipeline (dual-model ensemble)...")
        X, y_labels = self.load_data()
        y = self.prepare_labels_frequent(y_labels)
        
        print(f"Training set: {X.shape[0]} samples, {y.shape[1]} labels")
        
        # Train dual models
        dl_info, rf_info, ensemble_thresh = self.train_dual_models(X, y)
        
        # Generate submission
        try:
            X_test = np.load('icd-10-classification/test_data.npy')
            submission_file = self.generate_submission(
                [dl_info, rf_info], ensemble_thresh, X_test
            )
            
            print(f"\nSubmission ready: {submission_file}")
            
        except FileNotFoundError:
            print("❌ Test data not found!")
        
        print("Pipeline complete.")

def main():
    """Entry point for training and submission generation"""
    classifier = DualModelEnsembleClassifier()
    classifier.run_pipeline()

if __name__ == "__main__":
    main()