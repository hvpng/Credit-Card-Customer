import numpy as np

class LogisticRegressionNumpy:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        """Hàm kích hoạt Sigmoid: 1 / (1 + e^-z)"""
        # np.clip để tránh tràn số (overflow) khi tính exp
        z = np.clip(z, -250, 250)
        return 1 / (1 + np.exp(-z))

    def _binary_cross_entropy(self, y_true, y_pred):
        epsilon = 1e-15 
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss

    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # 1. Khởi tạo tham số (Weights & Bias) bằng 0
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.loss_history = []

        print(f"Training Logistic Regression (LR={self.learning_rate}, Iter={self.n_iterations})...")
        
        # 2. Vòng lặp tối ưu (Gradient Descent)
        for i in range(self.n_iterations):
            # A. Forward pass (Tính dự đoán): z = w*x + b
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)

            # B. Tính Gradient (Đạo hàm)
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # C. Cập nhật tham số (Update rule)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # D. Ghi lại Loss để vẽ biểu đồ
            if i % 100 == 0:
                current_loss = self._binary_cross_entropy(y, y_pred)
                self.loss_history.append(current_loss)
                print(f"Epoch {i}: Loss = {current_loss:.4f}")

        print("Training hoàn tất!")

    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        y_pred_proba = self.predict_proba(X)
        return np.where(y_pred_proba >= threshold, 1, 0)
    
def calculate_confusion_matrix(y_true, y_pred):
    """Tính TN, FP, FN, TP"""
    # True Positive (TP): Thực tế 1, Dự đoán 1
    TP = np.sum((y_true == 1) & (y_pred == 1))
    
    # True Negative (TN): Thực tế 0, Dự đoán 0
    TN = np.sum((y_true == 0) & (y_pred == 0))
    
    # False Positive (FP): Thực tế 0, Dự đoán 1
    FP = np.sum((y_true == 0) & (y_pred == 1))
    
    # False Negative (FN): Thực tế 1, Dự đoán 0
    FN = np.sum((y_true == 1) & (y_pred == 0))
    
    return TN, FP, FN, TP

def print_classification_report(y_true, y_pred):
    TN, FP, FN, TP = calculate_confusion_matrix(y_true, y_pred)
    
    # Tính các chỉ số
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    
    # Thêm epsilon để tránh chia cho 0
    epsilon = 1e-15
    precision = TP / (TP + FP + epsilon)
    recall = TP / (TP + FN + epsilon) 
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)
    
    print("\n=== MODEL EVALUATION REPORT ===")
    print(f"Confusion Matrix:\n [[TN={TN}  FP={FP}]\n  [FN={FN}  TP={TP}]]")
    print("-" * 30)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("===============================\n")
    
    return accuracy, precision, recall, f1