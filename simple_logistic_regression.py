import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import warnings

# 忽略警告
warnings.filterwarnings('ignore')

# 设置中文字体
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass  # 如果无法设置中文字体，继续使用默认字体


class CustomMetrics:
    """自定义评估指标"""

    def compute_all_metrics(y_true, y_pred):
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))

        accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': np.array([[tn, fp], [fn, tp]])
        }


class DataProcessor:
    def train_test_split(X, y, test_size=0.2, random_state=42):
        np.random.seed(random_state)
        n = len(X)
        n_test = int(n * test_size)
        indices = np.random.permutation(n)

        test_idx = indices[:n_test]
        train_idx = indices[n_test:]

        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    def standard_scaler(X):
        """向量化标准化"""
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        # 避免除零，但保持向量化操作
        std[std == 0] = 1
        return (X - mean) / std


class MyLogisticRegression:
    def __init__(self, learning_rate=0.1, n_iter=200, verbose=True, early_stop=True):
        self.lr = learning_rate
        self.n_iter = n_iter
        self.verbose = verbose
        self.early_stop = early_stop

        self.weights = None
        self.bias = 0
        self.loss_history = []
        self.train_time = 0

    def _sigmoid(self, z):
        positive = z >= 0
        negative = ~positive

        result = np.zeros_like(z)
        result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
        result[negative] = np.exp(z[negative]) / (1.0 + np.exp(z[negative]))

        return np.clip(result, 1e-10, 1 - 1e-10)  # 避免极端值

    def _loss(self, y_true, y_pred):
        """向量化损失计算"""
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def fit(self, X, y):
        start_time = time.time()
        m, n = X.shape

        # 初始化参数
        self.weights = np.zeros(n)
        self.bias = 0

        # 预计算X的转置
        X_T = X.T

        best_loss = float('inf')
        patience = 20  # 提前停止的耐心值
        patience_counter = 0

        # 训练循环
        for i in range(self.n_iter):
            # 前向传播
            z = X @ self.weights + self.bias
            y_pred = self._sigmoid(z)

            # 计算损失
            loss = self._loss(y, y_pred)
            self.loss_history.append(loss)

            # 提前停止检查
            if self.early_stop and i > 10:
                if loss < best_loss - 1e-4:
                    best_loss = loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        if self.verbose:
                            print(f"提前停止于第{i}次迭代")
                        break

            # 计算梯度（向量化）
            error = y_pred - y
            dw = (X_T @ error) / m
            db = np.mean(error)

            # 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # 减少打印频率以节省时间
            if self.verbose and i % 50 == 0:
                y_pred_class = (y_pred > 0.5).astype(int)
                metrics = CustomMetrics.compute_all_metrics(y, y_pred_class)
                print(f"迭代 {i:4d} | 损失: {loss:.4f} | 准确率: {metrics['accuracy']:.4f}")

        self.train_time = time.time() - start_time

        if self.verbose:
            print(f"\n训练完成！用时: {self.train_time:.2f}秒")
            print(f"最终损失: {self.loss_history[-1]:.4f}")

        return self

    def predict_proba(self, X):
        """预测概率"""
        z = X @ self.weights + self.bias
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):
        """预测类别"""
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(self, X, y):
        """评估模型"""
        y_pred = self.predict(X)
        return CustomMetrics.compute_all_metrics(y, y_pred)


def load_and_preprocess_data(filepath):
    """优化版数据预处理"""
    print("加载并预处理数据...")

    try:
        df = pd.read_csv(filepath)
        print(f"数据集形状: {df.shape}")
    except Exception as e:
        print(f"加载数据失败: {e}")
        return None, None, None

    # 创建副本
    df_clean = df.copy()

    # 删除不必要的列
    if 'customerID' in df_clean.columns:
        df_clean = df_clean.drop('customerID', axis=1)

    # 处理TotalCharges列
    if 'TotalCharges' in df_clean.columns:
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
        df_clean['TotalCharges'].fillna(df_clean['TotalCharges'].median(), inplace=True)

    # 分离特征和目标变量
    X = df_clean.drop('Churn', axis=1)
    y = df_clean['Churn'].map({'Yes': 1, 'No': 0}).values

    print(f"目标变量分布: 未流失={sum(y == 0)}, 已流失={sum(y == 1)}")
    print(f"流失率: {sum(y == 1) / len(y):.2%}")

    # 分离数值型和类别型特征
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    print(f"数值型特征: {len(numerical_cols)}个, 类别型特征: {len(categorical_cols)}个")

    # 处理数值型特征（填充缺失值）
    X_numerical = X[numerical_cols].copy()
    X_numerical = X_numerical.fillna(X_numerical.median())

    # 处理类别型特征（使用factorize，比map快）
    X_categorical = pd.DataFrame()
    for col in categorical_cols:
        X_categorical[col] = pd.factorize(X[col])[0]  # 使用factorize更快

    # 合并特征
    if len(categorical_cols) > 0:
        X_combined = pd.concat([X_numerical, X_categorical], axis=1)
        all_feature_names = numerical_cols + categorical_cols
    else:
        X_combined = X_numerical
        all_feature_names = numerical_cols

    print(f"预处理完成，总特征数: {X_combined.shape[1]}")

    return X_combined.values, y, all_feature_names


def create_simple_visualization(model, train_eval, test_eval, feature_names):
    """创建简化版可视化图表"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. 损失曲线
    axes[0, 0].plot(model.loss_history, 'b-', linewidth=2)
    axes[0, 0].set_title('Training Loss Curve')
    axes[0, 0].set_xlabel('Iterations')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 准确率对比
    axes[0, 1].bar(['Train', 'Test'],
                   [train_eval['accuracy'], test_eval['accuracy']],
                   color=['blue', 'orange'])
    axes[0, 1].set_title('Model Accuracy Comparison')
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 混淆矩阵
    cm = test_eval['confusion_matrix']
    im = axes[1, 0].imshow(cm, cmap='Blues')
    axes[1, 0].set_title('Confusion Matrix (Test Set)')
    axes[1, 0].set_xticks([0, 1])
    axes[1, 0].set_yticks([0, 1])
    axes[1, 0].set_xticklabels(['Pred 0', 'Pred 1'])
    axes[1, 0].set_yticklabels(['True 0', 'True 1'])

    # 添加数字
    for i in range(2):
        for j in range(2):
            axes[1, 0].text(j, i, str(cm[i, j]),
                            ha='center', va='center',
                            color='white' if cm[i, j] > cm.max() / 2 else 'black')

    # 4. 特征重要性（只显示前10个）
    if len(model.weights) > 10:
        indices = np.argsort(np.abs(model.weights))[-10:]
        top_features = [feature_names[i] for i in indices]
        top_weights = model.weights[indices]
    else:
        top_features = feature_names
        top_weights = model.weights

    axes[1, 1].barh(range(len(top_weights)), top_weights)
    axes[1, 1].set_yticks(range(len(top_weights)))
    axes[1, 1].set_yticklabels(top_features, fontsize=8)
    axes[1, 1].set_title('Top Feature Importance')
    axes[1, 1].set_xlabel('Weight Value')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('simplified_results.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("✓ 结果已保存为: simplified_results.png")


def run_simplified_project():
    """简化版主函数"""
    print("=" * 60)
    print("简化版逻辑回归 - 电信客户流失预测")
    print("=" * 60)

    # 1. 加载数据
    filepath = r'C:\Users\25452\Desktop\WA_Fn-UseC_-Telco-Customer-Churn.csv'
    X, y, feature_names = load_and_preprocess_data(filepath)

    if X is None:
        return

    # 2. 数据标准化
    X_scaled = DataProcessor.standard_scaler(X)
    print("✓ 数据标准化完成")

    # 3. 数据分割
    X_train, X_test, y_train, y_test = DataProcessor.train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    print(f"训练集: {X_train.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")

    # 4. 训练模型
    print("\n训练模型...")
    model = MyLogisticRegression(
        learning_rate=0.1,
        n_iter=200,  # 减少迭代次数，使用提前停止
        verbose=True,
        early_stop=True
    )
    model.fit(X_train, y_train)

    # 5. 评估模型
    print("\n模型评估:")
    train_eval = model.evaluate(X_train, y_train)
    test_eval = model.evaluate(X_test, y_test)

    print(f"训练集 - 准确率: {train_eval['accuracy']:.4f}, "
          f"精确率: {train_eval['precision']:.4f}, "
          f"召回率: {train_eval['recall']:.4f}")

    print(f"测试集 - 准确率: {test_eval['accuracy']:.4f}, "
          f"精确率: {test_eval['precision']:.4f}, "
          f"召回率: {test_eval['recall']:.4f}")

    # 6. 显示混淆矩阵
    cm = test_eval['confusion_matrix']
    print(f"\n混淆矩阵:")
    print(f"TN={cm[0, 0]}, FP={cm[0, 1]}, FN={cm[1, 0]}, TP={cm[1, 1]}")

    # 7. 特征重要性分析
    print(f"\n特征重要性 (前5个):")
    abs_weights = np.abs(model.weights)
    top_indices = np.argsort(abs_weights)[-5:][::-1]

    for i, idx in enumerate(top_indices):
        weight = model.weights[idx]
        feature = feature_names[idx]
        importance = abs_weights[idx] / np.sum(abs_weights) * 100
        direction = "正相关" if weight > 0 else "负相关"
        print(f"  {i + 1}. {feature}: {weight:7.4f} ({importance:5.1f}%) - {direction}")

    # 8. 生成可视化
    print("\n生成可视化图表...")
    create_simple_visualization(model, train_eval, test_eval, feature_names)

    print("=" * 60)
    print("项目完成！")
    print("=" * 60)


def main():
    run_simplified_project()


if __name__ == "__main__":
    main()