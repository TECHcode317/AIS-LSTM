import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                            recall_score, f1_score, confusion_matrix,
                            roc_curve, auc, precision_recall_curve)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import random
import re
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import time


plt.style.use('seaborn-v0_8')
sns.set_theme(style="whitegrid", palette="husl")

class EnhancedAISDetector:
    def __init__(self, feature_size, num_classes):
        self.feature_size = feature_size
        self.num_classes = num_classes
        self.memory_cells = defaultdict(list)
        self.affinity_threshold = 0.85
        self.mutation_rate = 0.15
        self.max_cells_per_class = 50
        self.affinity_history = []
        self.detector_diversity = []

    def calculate_affinity(self, vec1, vec2):
        norm_vec1 = vec1 / (np.linalg.norm(vec1) + 1e-10)
        norm_vec2 = vec2 / (np.linalg.norm(vec2) + 1e-10)
        return np.einsum('i,i->', norm_vec1, norm_vec2)

    def mutate_detector(self, detector):
        mutation_mask = np.random.rand(*detector.shape) < self.mutation_rate
        mutation_values = np.random.normal(0, 0.05, size=detector.shape)
        return np.clip(detector + (mutation_mask * mutation_values), -1, 1)

    def train(self, X, y):
        unique_labels = np.unique(y)
        epoch_affinities = []

        for label in unique_labels:
            label_samples = X[y == label]

            if len(label_samples) > 1000:
                label_samples = label_samples[np.random.choice(len(label_samples), 1000, replace=False)]

            for sample in label_samples:
                best_affinity = -1
                cells_to_check = random.sample(self.memory_cells.get(label, []),
                                 min(10, len(self.memory_cells.get(label, []))))

                for cell in cells_to_check:
                    affinity = self.calculate_affinity(sample, cell)
                    epoch_affinities.append(affinity)
                    if affinity > best_affinity:
                        best_affinity = affinity

                if best_affinity < self.affinity_threshold:
                    self.memory_cells[label].append(sample)
                elif self.memory_cells[label]:
                    cloned = self.mutate_detector(random.choice(self.memory_cells[label]))
                    self.memory_cells[label].append(cloned)

                if len(self.memory_cells[label]) > self.max_cells_per_class:
                    self.memory_cells[label] = random.sample(self.memory_cells[label], self.max_cells_per_class)


        if epoch_affinities:
            self.affinity_history.append(np.mean(epoch_affinities))
            self.detector_diversity.append(len(self.memory_cells))

    def plot_training_metrics(self):
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(self.affinity_history, marker='o', color='#1f77b4')
        plt.title('Average Affinity During Training', fontsize=12)
        plt.xlabel('Training Iteration', fontsize=10)
        plt.ylabel('Affinity Score', fontsize=10)
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(self.detector_diversity, marker='o', color='#ff7f0e')
        plt.title('Detector Diversity Growth', fontsize=12)
        plt.xlabel('Training Iteration', fontsize=10)
        plt.ylabel('Number of Detectors', fontsize=10)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def predict(self, X):
        predictions = []
        confidences = []

        for sample in X:
            best_label = -1
            best_affinity = -1

            for label, cells in self.memory_cells.items():
                for cell in cells:
                    affinity = self.calculate_affinity(sample, cell)
                    if affinity > best_affinity:
                        best_affinity = affinity
                        best_label = label

            predictions.append(best_label)
            confidences.append(best_affinity)

        return np.array(predictions), np.array(confidences)


class EnhancedHybridModel:
    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.ais = EnhancedAISDetector(input_shape[1], num_classes)
        self.model = self._build_enhanced_lstm_model()
        self.classes_ = None
        self.pca = PCA(n_components=32)
        self.training_times = []

    def _build_enhanced_lstm_model(self):
        inputs = Input(shape=self.input_shape)
        x = LSTM(64, return_sequences=True, recurrent_dropout=0.1)(inputs)
        x = BatchNormalization()(x)
        x = LSTM(32)(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = Dense(16, activation='relu')(x)
        outputs = Dense(self.num_classes, activation='softmax')(x)

        model = Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def train(self, X_train, y_train, X_val, y_val, ais_epochs=3, lstm_epochs=10, batch_size=128):
        self.classes_ = np.unique(y_train)

    
        print("Training AIS detector...")
        start_time = time.time()
        X_train_pca = self.pca.fit_transform(X_train.reshape(-1, self.input_shape[1]))

        for epoch in range(ais_epochs):
            epoch_start = time.time()
            print(f"AIS Epoch {epoch+1}/{ais_epochs}")
            self.ais.train(X_train_pca, y_train)
            self.training_times.append(('AIS', epoch+1, time.time() - epoch_start))

       
        self.ais.plot_training_metrics()

      
        print("\nTraining LSTM model...")
        y_train_cat = to_categorical(y_train, num_classes=self.num_classes)
        y_val_cat = to_categorical(y_val, num_classes=self.num_classes)

        lstm_start = time.time()
        history = self.model.fit(
            X_train, y_train_cat,
            validation_data=(X_val, y_val_cat),
            epochs=lstm_epochs,
            batch_size=batch_size,
            verbose=1
        )
        self.training_times.append(('LSTM', lstm_epochs, time.time() - lstm_start))


        self.plot_training_history(history)
        self.plot_training_times()

        return history

    def plot_training_history(self, history):
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Train Accuracy', color='#1f77b4')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='#ff7f0e')
        plt.title('Model Accuracy', fontsize=12)
        plt.ylabel('Accuracy', fontsize=10)
        plt.xlabel('Epoch', fontsize=10)
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Train Loss', color='#1f77b4')
        plt.plot(history.history['val_loss'], label='Validation Loss', color='#ff7f0e')
        plt.title('Model Loss', fontsize=12)
        plt.ylabel('Loss', fontsize=10)
        plt.xlabel('Epoch', fontsize=10)
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_training_times(self):
        times_df = pd.DataFrame(self.training_times, columns=['Component', 'Epoch', 'Time'])
        component_times = times_df.groupby('Component')['Time'].sum().reset_index()

        plt.figure(figsize=(8, 5))
        ax = sns.barplot(x='Component', y='Time', data=component_times, palette=['#1f77b4', '#ff7f0e'])
        plt.title('Training Time by Component', fontsize=12)
        plt.ylabel('Time (seconds)', fontsize=10)
        plt.xlabel('Component', fontsize=10)

        for p in ax.patches:
            ax.annotate(f"{p.get_height():.1f}s",
                       (p.get_x() + p.get_width() / 2., p.get_height()),
                       ha='center', va='center',
                       xytext=(0, 10),
                       textcoords='offset points')

        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def predict(self, X):
        X_pca = self.pca.transform(X.reshape(-1, self.input_shape[1]))
        ais_preds, ais_confidences = self.ais.predict(X_pca)
        lstm_probs = self.model.predict(X, verbose=0)
        lstm_preds = np.argmax(lstm_probs, axis=1)

        final_preds = []
        for i in range(len(X)):
            if ais_confidences[i] > 0.9:
                final_preds.append(ais_preds[i])
            else:
                final_preds.append(lstm_preds[i])

        return np.array(final_preds), ais_confidences, lstm_probs


def load_and_preprocess_data():
    file_name = "WebAttacks.pcap_ISCX.csv"
    df = pd.read_csv(file_name)
    df.columns = df.columns.str.strip()

    if 'Label' not in df.columns:
        raise ValueError("Label column not found after cleaning. Available columns: " + str(df.columns.tolist()))

    print("\nUnique labels in dataset before cleaning:")
    print(df['Label'].unique())

    def clean_label(label):
        label = str(label)
        label = re.sub(r'[^\x00-\x7F]+', '-', label)
        if 'Brute Force' in label or 'BruteForce' in label:
            return 'Web Attack - Brute Force'
        elif 'XSS' in label:
            return 'Web Attack - XSS'
        elif 'Sql Injection' in label or 'SQL Injection' in label:
            return 'Web Attack - Sql Injection'
        elif label == 'BENIGN':
            return 'BENIGN'
        return label.strip()

    df['Label'] = df['Label'].apply(clean_label)

    print("\nUnique labels in dataset after cleaning:")
    print(df['Label'].unique())

    expected_labels = {'BENIGN', 'Web Attack - Brute Force',
                      'Web Attack - XSS', 'Web Attack - Sql Injection'}
    actual_labels = set(df['Label'].unique())

    if not expected_labels.issubset(actual_labels):
        missing = expected_labels - actual_labels
        raise ValueError(f"Missing expected labels after cleaning: {missing}. Found labels: {actual_labels}")

    X = df.drop('Label', axis=1)
    y = df['Label']

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)


    plt.figure(figsize=(12, 6))
    sns.boxplot(data=pd.DataFrame(X_scaled).iloc[:, :20])  # First 20 features
    plt.title('Normalized Feature Distributions', fontsize=12)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()


    plt.figure(figsize=(8, 5))
    sns.countplot(x=y, palette='husl')
    plt.title('Class Distribution', fontsize=12)
    plt.xlabel('Class', fontsize=10)
    plt.ylabel('Count', fontsize=10)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    X_reshaped = X_scaled.reshape(X_scaled.shape[0], 1, X_scaled.shape[1])

    return X_reshaped, y_encoded, le


def evaluate_model(y_true, y_pred, label_encoder, lstm_probs=None, ais_confidences=None):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    class_names = label_encoder.classes_
    n_classes = len(class_names)

   
    print("\n===================== Performance Metrics =====================")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

 
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=12)
    plt.ylabel('True Label', fontsize=10)
    plt.xlabel('Predicted Label', fontsize=10)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

   
    if lstm_probs is not None and n_classes > 1:
       
        plt.figure(figsize=(8, 6))
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true == i, lstm_probs[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2,
                     label=f'{class_names[i]} (AUC = {roc_auc:.2f})')

        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=10)
        plt.ylabel('True Positive Rate', fontsize=10)
        plt.title('Multiclass ROC Curves (One-vs-Rest)', fontsize=12)
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        
        plt.figure(figsize=(8, 6))
        for i in range(n_classes):
            precision_curve, recall_curve, _ = precision_recall_curve(y_true == i, lstm_probs[:, i])
            plt.plot(recall_curve, precision_curve, lw=2,
                     label=f'{class_names[i]}')

        plt.xlabel('Recall', fontsize=10)
        plt.ylabel('Precision', fontsize=10)
        plt.title('Multiclass Precision-Recall Curves', fontsize=12)
        plt.legend(loc="upper right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


    if ais_confidences is not None:
        plt.figure(figsize=(8, 6))
        sns.histplot(ais_confidences, bins=30, kde=True, color='#2CA02C')
        plt.title('Distribution of Antibody Affinities', fontsize=12)
        plt.xlabel('Affinity Score', fontsize=10)
        plt.ylabel('Count', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return accuracy, precision, recall, f1


def main():
    
    print("Loading and preprocessing data...")
    try:
        X, y, label_encoder = load_and_preprocess_data()
    except Exception as e:
        print(f"\nError loading data: {str(e)}")
        return

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print("\nInitializing hybrid model...")
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = len(label_encoder.classes_)

    hybrid_model = EnhancedHybridModel(input_shape, num_classes)

   
    print("\nStarting training...")
    start_time = time.time()
    history = hybrid_model.train(X_train, y_train, X_test, y_test)
    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time:.2f} seconds")

    
    print("\nEvaluating model...")
    y_pred, ais_confidences, lstm_probs = hybrid_model.predict(X_test)

    
    evaluate_model(y_test, y_pred, label_encoder, lstm_probs, ais_confidences)

    
    visualize_detector_space(hybrid_model, X_test, y_test, label_encoder)

def visualize_detector_space(model, X_test, y_test, label_encoder):
    """Visualize the AIS detector space using t-SNE"""
    X_pca = model.pca.transform(X_test.reshape(-1, model.input_shape[1]))


    all_detectors = []
    detector_labels = []
    for label, cells in model.ais.memory_cells.items():
        all_detectors.extend(cells)
        detector_labels.extend([label]*len(cells))

    if not all_detectors:
        print("No detectors available for visualization")
        return

    
    combined = np.vstack([X_pca, np.array(all_detectors)])
    combined_labels = np.hstack([y_test, np.array(detector_labels)])
    is_detector = np.hstack([np.zeros(len(X_pca)), np.ones(len(all_detectors))])

  
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(combined)-1))
    embedded = tsne.fit_transform(combined)

   
    plt.figure(figsize=(12, 8))
    colors = ['#1F77B4', '#FF7F0E', '#2CA02C', '#D62728']  

   
    for i, class_name in enumerate(label_encoder.classes_):
        class_mask = (combined_labels == i) & (is_detector == 0)
        plt.scatter(embedded[class_mask, 0], embedded[class_mask, 1],
                    color=colors[i], alpha=0.5, s=50,
                    label=f'{class_name} (test)')

  
    for i, class_name in enumerate(label_encoder.classes_):
        class_mask = (combined_labels == i) & (is_detector == 1)
        plt.scatter(embedded[class_mask, 0], embedded[class_mask, 1],
                    color=colors[i], marker='x', s=100, linewidth=2,
                    label=f'{class_name} (detectors)')

    plt.title('t-SNE Visualization of Detector Space', fontsize=12)
    plt.xlabel('t-SNE Dimension 1', fontsize=10)
    plt.ylabel('t-SNE Dimension 2', fontsize=10)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
